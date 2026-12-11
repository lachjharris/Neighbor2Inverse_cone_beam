import lightning as pl
import os
import contextlib
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from lightning.pytorch.callbacks import Callback
import yaml
from torchvision.utils import save_image
from torch_radon import Radon, RadonFanbeam
import pandas as pd
from utilForwardProp import propTIE_torch
from astra_cone_array import astra_cone_from_array, astra_cone_forward_from_volume # our cone beam FDK / forward projector
import h5py

torch.autograd.set_detect_anomaly(True)
operation_seed_counter = 0

def get_generator(device="cuda"):
    global operation_seed_counter
    operation_seed_counter += 1
    g_cuda_generator = torch.Generator(device=device)
    g_cuda_generator.manual_seed(operation_seed_counter)
    return g_cuda_generator

def space_to_depth(x, block_size): # helper for generate_subimages
    n, c, h, w = x.size()
    unfolded_x = torch.nn.functional.unfold(x, block_size, stride=block_size) # chop image into 2x2 cells
    return unfolded_x.view(n, c * block_size**2, h // block_size,               # basically reshape
                           w // block_size)

def generate_subimages(img, mask): # generate_mask_pair builds two big True/False masks that say which pixel to keep from each 2x2 cell
    n, c, h, w = img.shape         # this function then pulls out those pixels (take masks output of generate_mask_pair as input)
    subimage = torch.zeros(n,      # prepare half res output image (full of zeros)
                           c,
                           h // 2,
                           w // 2,
                           dtype=img.dtype,
                           layout=img.layout,
                           device=img.device)
    # per channel (angle) note this could be confusing because we are used to seeing channels = 1 because greyscale (no RGB) but here channels are angles.
    for i in range(c):
        img_per_channel = space_to_depth(img[:, i:i + 1, :, :], block_size=2)
        img_per_channel = img_per_channel.permute(0, 2, 3, 1).reshape(-1)
        subimage[:, i:i + 1, :, :] = img_per_channel[mask].reshape( # apply the mask
            n, h // 2, w // 2, 1).permute(0, 3, 1, 2)
    return subimage


def generate_mask_pair(img, generator=None):
    # prepare masks (N x C x H/2 x W/2) (boolean masks used by generate_subimages above)
    # generator: optional torch.Generator (same device as img) for reproducible masks;
    # default None keeps the original behaviour (global seed counter).
    if generator is None:                               # random number generator. This is seeded for validation so that the mask for validation is always the same. 
        generator = get_generator(device=img.device)    # It is not seeded for training
    n, c, h, w = img.shape                              # unpack the projection images so the dimensions can be used as variables 
    device = img.device
    mask1 = torch.zeros(size=(n * h // 2 * w // 2 * 4, ),
                        dtype=torch.bool,
                        device=img.device)
    mask2 = torch.zeros(size=(n * h // 2 * w // 2 * 4, ),
                        dtype=torch.bool,
                        device=img.device)
    # prepare random mask pairs
    idx_pair = torch.tensor(
        [[0, 1], [0, 2], [1, 3], [2, 3], [1, 0], [2, 0], [3, 1], [3, 2]], # the 8 allowed combinations of neighbouring pixels for a given 2x2 square labelled as:  0 1
        dtype=torch.int64,                                                                                                                                       # 2 3 
        device=img.device)
    rd_idx = torch.zeros(size=(n * h // 2 * w // 2, ),
                         dtype=torch.int64, device=img.device)
    
    torch.randint(low=0,                            # Generate a random number between 0 and 7 (corresponding to one of the eight possible pairings) for each 2x2 cell in the projection 
                  high=8,
                  size=(n * h // 2 * w // 2, ),     # size is how many random numbers to generate, corresponding to the number of 2x2 cells in a projection (n=1 in make_cone_pair)
                  generator=generator,
                  out=rd_idx)
    rd_pair_idx = idx_pair[rd_idx]                  # extract the pair corresponding to the random number generated 
    rd_pair_idx += torch.arange(start=0,                            # this confuses me a bit 
                                end=n * h // 2 * w // 2 * 4,
                                step=4,
                                device=img.device).reshape(-1, 1)
    # get masks
    mask1[rd_pair_idx[:, 0]] = 1
    mask2[rd_pair_idx[:, 1]] = 1
    return mask1, mask2 # output is fed into generate_subimages

class Neighbor2NeighborModule(pl.LightningModule):
    def __init__(self, 
                 network, 
                 Lambda1, 
                 Lambda2, 
                 increase_ratio, 
                 n_epoch, 
                 lr, 
                 loss_type='mse', 
                 optimizer_algo='Adam', 
                 scheduler_algo='MultiStepLR', 
                 optimizer_params={}, 
                 scheduler_params={}, 
                gamma=0.5):
        
        super().__init__()
        self.network = network
        self.Lambda1 = Lambda1
        self.Lambda2 = Lambda2
        self.increase_ratio = increase_ratio
        self.n_epoch = n_epoch
        self.lr = lr
        self.loss_type = loss_type
        self.optimizer_algo = optimizer_algo
        self.optimizer_params = optimizer_params
        self.scheduler_algo = scheduler_algo
        self.scheduler_params = scheduler_params
        self.gamma = gamma
    def forward(self, x):
        return self.network(x)

    def training_step(self, batch, batch_idx):
        noisy = batch
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)
        
        with torch.no_grad():
            noisy_denoised = self(noisy)
            
        noisy_sub1_denoised = generate_subimages(noisy_denoised, mask1)
        noisy_sub2_denoised = generate_subimages(noisy_denoised, mask2)

        noisy_output = self(noisy_sub1)
        noisy_target = noisy_sub2
        
        Lambda = self.current_epoch / self.n_epoch * self.increase_ratio
        diff = noisy_output - noisy_target
        exp_diff = noisy_sub1_denoised - noisy_sub2_denoised

        if self.loss_type == 'mse':
            loss1 = torch.mean(diff**2)
            loss2 = Lambda * torch.mean((diff - exp_diff)**2)
            
        if self.loss_type == 'l1':
            loss1 = torch.mean(torch.abs(diff))
            loss2 = Lambda * torch.mean(torch.abs(diff - exp_diff))
            
        loss = self.Lambda1 * loss1 + self.Lambda2 * loss2
        
        self.log('train_loss1', loss1,  on_epoch=True, sync_dist=True)
        self.log('train_loss2', loss2,  on_epoch=True, sync_dist=True)
        self.log('train_loss', loss,  on_epoch=True, sync_dist=True, prog_bar=True)
        return loss
        
    def get_train_images(self, batch, batch_idx):
        noisy = batch
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)
        
        with torch.no_grad():
            noisy_denoised = self(noisy)
            
        noisy_sub1_denoised = generate_subimages(noisy_denoised, mask1)
        noisy_sub2_denoised = generate_subimages(noisy_denoised, mask2)

        noisy_output = self(noisy_sub1)
        noisy_target = noisy_sub2
        
        Lambda = 1
        diff = noisy_output - noisy_target
        exp_diff = noisy_sub1_denoised - noisy_sub2_denoised

        if self.loss_type == 'mse':
            loss1 = torch.mean(diff**2)
            loss2 = Lambda * torch.mean((diff - exp_diff)**2)
            
        if self.loss_type == 'l1':
            loss1 = torch.mean(torch.abs(diff))
            loss2 = Lambda * torch.mean(torch.abs(diff - exp_diff))
            
        loss = self.Lambda1 * loss1 + self.Lambda2 * loss2

        return loss1, loss2, loss, noisy, noisy_sub1, noisy_sub2, noisy_sub1_denoised, noisy_sub2_denoised

    def validation_step(self, batch, batch_idx):
        noisy = batch
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)
        
        with torch.no_grad():
            noisy_denoised = self(noisy)
            
        noisy_sub1_denoised = generate_subimages(noisy_denoised, mask1)
        noisy_sub2_denoised = generate_subimages(noisy_denoised, mask2)

        noisy_output = self(noisy_sub1)
        noisy_target = noisy_sub2
        
        Lambda = self.current_epoch / self.n_epoch * self.increase_ratio
        diff = noisy_output - noisy_target
        exp_diff = noisy_sub1_denoised - noisy_sub2_denoised

        if self.loss_type == 'mse':
            loss1 = torch.mean(diff**2)
            loss2 = torch.mean((diff - exp_diff)**2)
            
        if self.loss_type == 'l1':
            loss1 = torch.mean(torch.abs(diff))
            loss2 = torch.mean(torch.abs(diff - exp_diff))
            
        loss = self.Lambda1 * loss1 + self.Lambda2 * loss2
        
        self.log('val_loss1', loss1,  on_epoch=True, sync_dist=True)
        self.log('val_loss2', loss2,  on_epoch=True, sync_dist=True)
        self.log('val_loss', loss,  on_epoch=True, sync_dist=True, prog_bar=True)
        
        return loss

    def configure_optimizers(self):
        if self.optimizer_algo == "Adam":
            optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, **self.optimizer_params)
        if self.optimizer_algo == "AdamW":
            optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, **self.optimizer_params)

        if self.scheduler_algo == "CosineAnnealingWarmRestarts":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "StepLR":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "MultiStepLR":
             scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=[
                    int(20 * self.n_epoch/100) - 1,
                    int(40 * self.n_epoch/100) - 1,
                    int(60 * self.n_epoch/100) - 1,
                    int(80 * self.n_epoch/100) - 1
                ],
                 **self.scheduler_params
            )
            
        return {
           'optimizer': optimizer,
           'lr_scheduler': scheduler, 
           'monitor': 'val_loss'}
        

def cone_neg_log(proj):
    """
    -ln(I/I0) of flat-field-corrected projections (numpy, any shape), for cone training without
    phase retrieval. This is the ONLY log in that path: the FDK wrapper is then called with
    log_correction False and clip_nonpositive False. Values <= EPS (and NaN) are clipped to EPS
    first, as the wrapper's own log does. Returns (float32 array, number of clipped values).
    """
    eps = np.finfo(np.float32).eps
    p = np.asarray(proj, dtype=np.float32)
    bad = ~(p > eps)                      # also catches NaN
    n_clipped = int(bad.sum())
    out = -np.log(np.where(bad, eps, p)).astype(np.float32)
    return out, n_clipped


def summary_stats(x, chunk=64):
    """
    Diagnostic summary of a numpy array or torch tensor: mean, std, min, max over finite
    values, plus the number of non-finite values. Processed in chunks along the first axis
    with float64 accumulation, so large projection stacks don't need a full-size temporary.
    """
    n, s, ss = 0, 0.0, 0.0
    mn, mx = float("inf"), float("-inf")
    nonfinite = 0
    for i in range(0, x.shape[0], chunk):
        c = x[i:i + chunk]
        if isinstance(c, torch.Tensor):
            c = c.detach().double()
            finite = torch.isfinite(c)
            nonfinite += int((~finite).sum())
            c = c[finite]
            if c.numel():
                n += c.numel()
                s += float(c.sum())
                ss += float((c * c).sum())
                mn = min(mn, float(c.min()))
                mx = max(mx, float(c.max()))
        else:
            c = np.asarray(c, dtype=np.float64)
            finite = np.isfinite(c)
            nonfinite += int((~finite).sum())
            c = c[finite]
            if c.size:
                n += c.size
                s += float(c.sum())
                ss += float((c * c).sum())
                mn = min(mn, float(c.min()))
                mx = max(mx, float(c.max()))
    if n == 0:
        return "no finite values" + (f" NONFINITE={nonfinite}" if nonfinite else "")
    mean = s / n
    std = max(ss / n - mean * mean, 0.0) ** 0.5
    out = f"mean={mean:.5g} std={std:.5g} min={mn:.5g} max={mx:.5g}"
    return out + (f" NONFINITE={nonfinite}" if nonfinite else "")


class Neighbor2InverseSlice(pl.LightningModule):
    def __init__(self, 
                 network, 
                 Lambda1, 
                 Lambda2, 
                 increase_ratio, 
                 n_epoch, 
                 lr, 
                 loss_type='mse', 
                 optimizer_algo='Adam', 
                 scheduler_algo='MultiStepLR', 
                 optimizer_params={}, 
                 scheduler_params={}, 
                gamma=0.5,
                regularizer=True,
                df_stats_path = None,
                subsampling = 'projection',
                doPhaseRetrieval = False,
                PR_params = None,
                n_slices = 1,
                n_slicesPR = None,
                #sparseSampling = 1,
                #dataFidelity = False,
                sparseSampling = 1,
                dataFidelity = False,
                coneBeam = False,
                coneBeam_params = None,
                val_mask_seed = 0,
                val_batch_size = 8,
                snapshot_steps = None,
                snapshot_dir = None,
                cone_reg_mode = "upstream",
                cone_num_realizations = 4,
                cone_slices_per_realization = "split",
                cone_mix_realizations = False,
                cone_n_projections = None,
                reg_weight_max = None,
                ema_decays = None,
                cone_mini_batch_size = None,
                reg_ramp_epochs = None,
                grad_clip_norm = None,

                ):
        
        super().__init__()
        self.network = network
        if cone_reg_mode not in ("upstream", "mirrored"):
            raise ValueError(f"cone_reg_mode must be 'upstream' or 'mirrored', got {cone_reg_mode!r}")
        self.cone_reg_mode = cone_reg_mode  # cone L_reg correction, see cone_reg_correction
        # Cone training schedule per scan (defaults = the original behaviour):
        #   cone_num_realizations        fresh Neighbor masks per training scan
        #   cone_slices_per_realization  "split": the central slices are divided between the realizations
        #                                "all":   every realization trains on all central slices
        #   cone_mix_realizations        False: train each realization's slices right after building it
        #                                True:  build all realizations first, then draw every mini-batch
        #                                       at random across realizations (consecutive updates, and
        #                                       slices within a batch, use different masks); with L_reg,
        #                                       all corrections then use the weights from the scan's start
        if cone_slices_per_realization not in ("split", "all"):
            raise ValueError(f"cone_slices_per_realization must be 'split' or 'all', got {cone_slices_per_realization!r}")
        if int(cone_num_realizations) < 1:
            raise ValueError(f"cone_num_realizations must be >= 1, got {cone_num_realizations!r}")
        self.cone_num_realizations = int(cone_num_realizations)
        self.cone_slices_per_realization = cone_slices_per_realization
        self.cone_mix_realizations = bool(cone_mix_realizations)
        # Training slices per optimizer update (None -> CONE_MINI_BATCH_SIZE = 8). With "split", each
        # realization has 48 slices, so 4 / 8 / 12 / 16 / 24 give equal batches (12 / 6 / 4 / 3 / 2
        # updates per realization); otherwise each realization's last batch is smaller.
        # Note: ema_decays act per update, so a different batch size changes their window in epochs.
        if cone_mini_batch_size is None:
            self.cone_mini_batch_size = self.CONE_MINI_BATCH_SIZE
        else:
            if isinstance(cone_mini_batch_size, bool) or int(cone_mini_batch_size) != cone_mini_batch_size \
                    or int(cone_mini_batch_size) < 1:
                raise ValueError(f"cone_mini_batch_size must be a positive integer, got {cone_mini_batch_size!r}")
            self.cone_mini_batch_size = int(cone_mini_batch_size)
            if self.cone_mini_batch_size != self.CONE_MINI_BATCH_SIZE:
                print(f"Cone training mini-batch size: {self.cone_mini_batch_size} slices per update "
                      f"(default {self.CONE_MINI_BATCH_SIZE})")
        # Frames per scan (exact); must match coneBeam_params.total_rotation_deg (first-to-last arc).
        # None -> CONE_N_PROJECTIONS (2024, the original dataset).
        self.cone_n_projections = (int(cone_n_projections) if cone_n_projections is not None
                                   else self.CONE_N_PROJECTIONS)
        self.Lambda1 = Lambda1
        self.Lambda2 = Lambda2
        self.increase_ratio = increase_ratio
        # Optional cap on the cone L_reg weight (cone_reg_weight): None -> upstream's uncapped ramp.
        self.reg_weight_max = None if reg_weight_max is None else float(reg_weight_max)
        # Optional length of the cone L_reg ramp in epochs, separate from the run length n_epoch:
        # None -> n_epoch (upstream). E.g. n_epoch 150, reg_ramp_epochs 100, reg_weight_max 1.0:
        # epochs 0-99 exactly as a 100-epoch run, then the weight held at 1.0 for epochs 100-149.
        if reg_ramp_epochs is not None and (isinstance(reg_ramp_epochs, bool) or int(reg_ramp_epochs) != reg_ramp_epochs
                                            or int(reg_ramp_epochs) < 1):
            raise ValueError(f"reg_ramp_epochs must be a positive integer, got {reg_ramp_epochs!r}")
        self.reg_ramp_epochs = None if reg_ramp_epochs is None else int(reg_ramp_epochs)
        # Optional gradient-norm clipping for the cone path (manual optimisation, so Lightning's
        # gradient_clip_val does not apply): an update whose total gradient L2 norm exceeds
        # grad_clip_norm is scaled down to it before optimizer.step(). None -> no clipping.
        # The logged grad_norm is the norm before clipping; clipped updates are marked CLIPPED.
        if grad_clip_norm is not None and (isinstance(grad_clip_norm, bool) or float(grad_clip_norm) <= 0):
            raise ValueError(f"grad_clip_norm must be a positive number, got {grad_clip_norm!r}")
        self.grad_clip_norm = None if grad_clip_norm is None else float(grad_clip_norm)
        self.n_epoch = n_epoch
        self.lr = lr
        self.loss_type = loss_type
        self.optimizer_algo = optimizer_algo
        self.optimizer_params = optimizer_params
        self.scheduler_algo = scheduler_algo
        self.scheduler_params = scheduler_params
        self.gamma = gamma
        self.loss = torch.nn.MSELoss(reduction='mean')
        self.regularizer = regularizer
        self.df_stats = pd.read_csv(df_stats_path) if df_stats_path else None
        self.val_mask_seed = val_mask_seed      # cone validation: fixed Neighbor mask per val scan
        self.val_batch_size = val_batch_size    # cone validation: slices per forward pass
        self.snapshot_steps = set(snapshot_steps or [])  # diagnostic: optimizer steps to snapshot
        self.snapshot_dir = snapshot_dir                 # None -> <log_dir>/snapshots
        self.subsampling = subsampling
        self.n_slices = n_slices
        self.n_slicesPR = n_slicesPR

        if self.subsampling == 'sinogram':
            self.factor = 1 
        else:
            self.factor = 2
        self.doPhaseRetrieval = doPhaseRetrieval
        if self.doPhaseRetrieval:
            self.PR_params = dict(PR_params)  # cone L_reg (mirrored) needs delta, energy, z for TIE
            self.batchsizePR = PR_params['batchsizePR']
            self.beta = PR_params['beta']
            self.pixel_size = PR_params['pixel_size']
            self.wavelength = (12.398424 * 10**(-7)) / PR_params['energy']  # in cm
            self.mu = 4 * np.pi * self.beta / self.wavelength      
            self.sigma = PR_params['delta'] / self.mu * PR_params['z']

        self.sparseSampling = sparseSampling

        self.coneBeam = coneBeam
        self.coneBeam_params = coneBeam_params or {}
        # Cone path: doPhaseRetrieval True (all runs so far): subsample -> Paganin -> FDK.
        # False: subsample -> -ln(I/I0) (cone_neg_log) -> FDK, no Paganin; phase retrieval is done
        # afterwards on the denoised volume. The log is taken once, in cone_neg_log, so the FDK
        # wrapper's own log must be off (coneBeam_params.log_correction: False, stated explicitly).
        if self.coneBeam and not self.doPhaseRetrieval:
            if self.coneBeam_params.get("log_correction", True):
                raise ValueError(
                    "doPhaseRetrieval False takes -ln(I/I0) in cone_neg_log; set coneBeam_params."
                    "log_correction: False explicitly so the log is not taken twice"
                )

        # Cone training reuses each expensive FDK volume for multiple
        # genuine U-Net optimizer updates.
        if self.coneBeam:
            self.automatic_optimization = False
            if self.df_stats is None:
                raise ValueError(
                    "coneBeam=True requires df_stats_path (per-scan stats from 0_calculateStatsCone.py)"
                )

        # Optional exponential moving averages (EMA) of the weights, one per decay, e.g. [0.99, 0.996].
        # None or [] -> off (training and outputs unchanged). Training always uses the raw weights;
        # the EMA copies are only evaluated: validation L_Nei, prediction images, and stored in every
        # checkpoint under "ema" (the checkpoint's state_dict stays the raw weights). See _ema_update.
        self.ema_decays = [float(b) for b in (ema_decays or [])]
        for b in self.ema_decays:
            if not 0.0 < b < 1.0:
                raise ValueError(f"ema_decays must lie in (0, 1), got {b!r}")
        if len(set(self.ema_decays)) != len(self.ema_decays):
            raise ValueError(f"ema_decays must be distinct, got {self.ema_decays!r}")
        if self.ema_decays and not self.coneBeam:
            raise NotImplementedError("ema_decays is only implemented for the cone path (coneBeam: True)")
        # Cone loss: 'mse' (default) or 'l1' (upstream's l1: mean |.| for both L_Nei and L_reg).
        # Training, val_loss (LR scheduler, checkpoints) and val_loss1/2 use this loss; with 'l1'
        # validation also logs the MSE L_Nei (val_loss1_mse), comparable with MSE runs.
        if self.coneBeam and self.loss_type not in ("mse", "l1"):
            raise ValueError(f"cone loss_type must be 'mse' or 'l1', got {self.loss_type!r}")
        self._ema = {}         # decay -> {parameter name: float32 tensor}, bias-corrected EMA
        self._ema_steps = 0    # optimizer updates averaged so far (the same for every decay)

    def forward(self, x):
        return self.network(x)

    def on_validation_epoch_end(self):
        if self.coneBeam and self.trainer.sanity_checking is False:
            scheduler = self.lr_schedulers()
            val_loss = self.trainer.callback_metrics.get("val_loss")

            if val_loss is not None:
                scheduler.step(val_loss)
        
            lr = scheduler.optimizer.param_groups[0]["lr"]
            print(f"Epoch {self.current_epoch}: val_loss = {val_loss}, learning rate = {lr:.3e}")

    def normalize_cone(self, inpt, scan_id):
        """
        Per-scan normalization, cone-beam counterpart of normalize():
        whole-volume mean/std of the scan's full-resolution reconstruction.
        Subtract mean and divide by standard deviation
        """
        row = self.df_stats[self.df_stats["scan_id"].astype(str) == str(scan_id)]
        if len(row) != 1:
            raise KeyError(
                f"Expected exactly one stats row for scan_id '{scan_id}', found {len(row)}. "
                f"Run 0_calculateStatsCone.py for this scan."
            )
        mean, std = row[["mean", "std"]].values[0]
        return (inpt - float(mean)) / float(std)

    def cone_scan_stats(self, scan_id):
        """(mean, std) of the scan's full-resolution reconstruction, as used by normalize_cone."""
        row = self.df_stats[self.df_stats["scan_id"].astype(str) == str(scan_id)]
        if len(row) != 1:
            raise KeyError(
                f"Expected exactly one stats row for scan_id '{scan_id}', found {len(row)}. "
                f"Run 0_calculateStatsCone.py for this scan."
            )
        mean, std = row[["mean", "std"]].values[0]
        return float(mean), float(std)

    def reconstruct_cone(
        self,
        projections,
        detector_offset_m=None,
        source_offset_m=None,
        sample_offset_m=None,
    ):
        """
        Cone-beam FDK reconstruction using ASTRA. sample_offset_m: horizontal sample
        (rotation-axis) offset; passed to ASTRA only when nonzero.

        Args:
            projections:
                Phase-retrieved projections with shape
                [angles, rows, cols] or [angles, 1, rows, cols].

        Returns:
            torch.Tensor:
                Reconstructed volume [z, y, x].
        """

        if projections.ndim == 4:
            if projections.shape[1] != 1:
                raise ValueError(
                    f"Expected singleton channel dimension, "
                    f"got shape {tuple(projections.shape)}"
                )

            projections = projections[:, 0]

        if projections.ndim != 3:
            raise ValueError(
                f"Expected [angles, rows, cols], "
                f"got shape {tuple(projections.shape)}"
            )

        device = projections.device

        projections_np = (
            projections
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        cone_params = self.coneBeam_params.copy()
        if self.coneBeam and not self.doPhaseRetrieval:
            cone_params["clip_nonpositive"] = False   # -ln(I/I0) line integrals may be negative

        if detector_offset_m is not None:
            cone_params["horizontal_detector_offset_m"] = float(
                detector_offset_m
            )

        if source_offset_m is not None:
            cone_params["horizontal_source_offset_m"] = float(
                source_offset_m
            )

        if sample_offset_m:
            cone_params["horizontal_sample_offset_m"] = float(
                sample_offset_m
            )

        reconstruction_np = astra_cone_from_array(
            projections_np,
            **cone_params,
        )

        reconstruction = torch.from_numpy(      # convert the reconstructed numpy array into torch tensor 
            reconstruction_np
        ).to(
            device=device,
            dtype=torch.float32,
        )

        return reconstruction

    # ------------------------------------------------------------------
    # Cone-beam helpers (shared by training, validation and the LR range test)
    # ------------------------------------------------------------------
    # Fixed acquisition constants for the current cone-beam data.
    CONE_N_PROJECTIONS = 2024  # projections per scan (all frames; must match total_rotation_deg
                               # in coneBeam_params: 2023 steps x 0.178 deg = 360.094 deg)
    CONE_DETECTOR_ROWS = 512   # detector rows used (full WidePIX MPX3 height)
    CONE_CHUNK_ANGLES = 32     # projections Neighbor-subsampled per chunk
    CONE_SLICE_MARGIN = 32     # half-res slices excluded at each end of the volume
    # L_reg (mirrored): the forward projection of the finite reconstructed volume misses material
    # above/below it in the outermost detector rows (cone-beam truncation; ~6 rows here), so the
    # thickness steps down there and the TIE's second derivative spikes. Those rows are replaced
    # by the nearest unaffected row before propagation. They only feed end slices outside
    # CONE_SLICE_MARGIN.
    CONE_TIE_EDGE_ROWS = 8
    CONE_NUM_REALIZATIONS = 4  # fresh Neighbor masks per training scan
    CONE_MINI_BATCH_SIZE = 8   # default training slices per optimizer step (cone_mini_batch_size)

    def _unpack_cone_batch(self, batch):
        """Unwrap a cone DataLoader batch (batch size 1)."""
        path_proj, scan_id, detector_offset_m, source_offset_m, path_reco_fullres, sample_offset_m = batch
        return (
            path_proj[0],
            scan_id[0],
            detector_offset_m[0].item(),
            source_offset_m[0].item(),
            path_reco_fullres[0],
            sample_offset_m[0].item(),
        )

    def cone_slice_indices(self, n_slices):
        """Central half-res slices used for training and validation."""
        return torch.arange(
            self.CONE_SLICE_MARGIN,
            n_slices - self.CONE_SLICE_MARGIN,
            device=self.device,
        )

    def cone_training_slice_groups(self):
        """
        Shuffle the central half-res slices once and split them into
        cone_num_realizations non-overlapping groups (one group per Neighbor realization).
        """
        valid_indices = self.cone_slice_indices(self.CONE_DETECTOR_ROWS // 2)
        shuffled_indices = valid_indices[
            torch.randperm(valid_indices.numel(), device=self.device)
        ]
        return torch.chunk(shuffled_indices, self.cone_num_realizations)

    def _paganin_thickness_m(self, proj):
        """
        Paganin phase retrieval of a [angle, row, col] numpy stack on self.device.
        Returns projected thickness in metres as a float32 numpy array (on CPU).
        """
        proj_gpu = torch.from_numpy(proj).to(self.device)
        phase_mm = compute_paganin_batch(
            proj_gpu,
            mu=self.mu,
            sigma=self.sigma,
            pixel_size=self.pixel_size,
            batch_size=self.batchsizePR,
        )[:, 0]  # [angles, 1, rows, cols] -> [angles, rows, cols]

        # projected thickness: mm -> m for ASTRA geometry
        thickness_m = phase_mm.detach().cpu().numpy().astype(np.float32) * 1e-3

        del proj_gpu, phase_mm
        torch.cuda.empty_cache()
        return thickness_m

    def make_cone_pair(self, data, detector_offset_m, source_offset_m, generator=None, tag="", return_masks=False,
                       sample_offset_m=0.0):
        """
        turns one scan’s raw projections into the two training volumes: g1 and g2, subsampled, phase-retrieved and reconstructed. 
        It runs once per realisation (4 times per training scan) and once per validation scan
        One Neighbor realization for cone-beam Neighbor2Inverse:
        projections -> Neighbor subsampling (one mask, shared by all angles)
        -> Paganin -> cone-beam FDK.

        Args:
            data: open h5py dataset of flat-field-corrected projections [angle, row, col].
            detector_offset_m, source_offset_m, sample_offset_m: per-scan geometry offsets.
            generator: optional CPU torch.Generator. None draws a fresh mask from the
                global seed counter (training); a seeded generator gives a reproducible
                mask (validation).
            tag: label for the diagnostic prints (e.g. "e11 Mouse_5 r1").
            return_masks: also return this realization's Neighbor masks (needed by L_reg,
                which subsamples the forward-projected denoised volume with the same masks).

        Returns:
            (reco_sub1, reco_sub2): un-normalized half-resolution volumes on self.device,
            or (reco_sub1, reco_sub2, (mask1, mask2)) if return_masks.
        """
        n_projections = self.cone_n_projections
        detector_rows = self.CONE_DETECTOR_ROWS
        chunk_angles = self.CONE_CHUNK_ANGLES

        # Exact frame count: the angles come from linspace(0, total_rotation_deg, n), so a
        # different count would silently change the angular step.
        if data.shape[0] != n_projections or data.shape[1] < detector_rows:
            raise ValueError(
                f"Projection data shape {data.shape} does not match the expected "
                f"{n_projections} angles and at least {detector_rows} rows"
            )
        if generator is not None and generator.device.type != "cpu":
            raise ValueError("make_cone_pair expects a CPU generator (masks are built on CPU)")

        # Generate neighbor mask from one projection; reused for every angle.
        dummy = torch.from_numpy(data[0:1, :detector_rows, :]).unsqueeze(0)
        mask1, mask2 = generate_mask_pair(dummy, generator=generator) 

        g1 = np.empty(      # Reserve space for g1 and g2 (apparently faster than zeros)
            (n_projections, detector_rows // 2, data.shape[2] // 2), 
            dtype=np.float32,
        )
        g2 = np.empty_like(g1)

        for start in range(0, n_projections, chunk_angles): # subsample projections in chunks to save memory
            stop = min(start + chunk_angles, n_projections)
            projections = torch.from_numpy(
                data[start:stop, :detector_rows, :]
            ).unsqueeze(0)
            g1[start:stop] = generate_subimages(projections, mask1)[0].numpy() # apply the masks 
            g2[start:stop] = generate_subimages(projections, mask2)[0].numpy()

        print(f"Cone Neighbor pair: g1={g1.shape}, g2={g2.shape}")
        print(f"  diag {tag} proj    g1: {summary_stats(g1)}")
        print(f"  diag {tag} proj    g2: {summary_stats(g2)}")

        if self.doPhaseRetrieval:
            # Paganin phase (thickness) retrieval for both halves first (moved to CPU), then FDK, to limit peak GPU memory.
            g1_phase_m = self._paganin_thickness_m(g1)
            del g1
            g2_phase_m = self._paganin_thickness_m(g2)
            del g2

            print(f"Cone Paganin pair: g1={g1_phase_m.shape}, g2={g2_phase_m.shape}")
            print(f"  diag {tag} paganin g1: {summary_stats(g1_phase_m)}")
            print(f"  diag {tag} paganin g2: {summary_stats(g2_phase_m)}")
        else:
            # No phase retrieval: -ln(I/I0) of each half (the only log; see cone_neg_log). The
            # names g*_phase_m are kept for the FDK code below; these are line integrals, not thickness.
            g1_phase_m, n1 = cone_neg_log(g1)
            del g1
            g2_phase_m, n2 = cone_neg_log(g2)
            del g2
            print(f"Cone -ln(I/I0) pair (no phase retrieval): g1={g1_phase_m.shape}, g2={g2_phase_m.shape}, "
                  f"clipped values: g1 {n1}, g2 {n2}")
            print(f"  diag {tag} neglog  g1: {summary_stats(g1_phase_m)}")
            print(f"  diag {tag} neglog  g2: {summary_stats(g2_phase_m)}")

        # Cone-beam FDK. Rebinding each name drops the numpy array as it moves to the GPU.
        g1_phase_m = torch.from_numpy(g1_phase_m).to(self.device) # move data to GPU
        reco_sub1 = self.reconstruct_cone( 
            g1_phase_m,
            detector_offset_m=detector_offset_m,
            source_offset_m=source_offset_m,
            sample_offset_m=sample_offset_m,
        )
        del g1_phase_m
        torch.cuda.empty_cache()

        g2_phase_m = torch.from_numpy(g2_phase_m).to(self.device)
        reco_sub2 = self.reconstruct_cone(
            g2_phase_m,
            detector_offset_m=detector_offset_m,
            source_offset_m=source_offset_m,
            sample_offset_m=sample_offset_m,
        )
        del g2_phase_m
        torch.cuda.empty_cache()

        print(
            f"Cone FDK pair: g1={tuple(reco_sub1.shape)}, g2={tuple(reco_sub2.shape)}"
        )
        print(f"  diag {tag} fdk     g1: {summary_stats(reco_sub1)}")
        print(f"  diag {tag} fdk     g2: {summary_stats(reco_sub2)}")
        if return_masks:
            return reco_sub1, reco_sub2, (mask1, mask2)
        return reco_sub1, reco_sub2

    # ------------------------------------------------------------------
    # L_reg for the cone path (Neighbor2Inverse Eq. 7, Huang et al. Eq. 7)
    # ------------------------------------------------------------------

    def cone_reg_weight(self):
        """
        Upstream's L_reg weight schedule: 0 at epoch 0, increase_ratio * (n_epoch - 1) / n_epoch at the end.
        With reg_weight_max set, the ramp is held at that value once it gets there
        (e.g. increase_ratio 2, reg_weight_max 1, n_epoch 50: weight 1 from epoch 25 on).
        With reg_ramp_epochs set, the ramp runs over that many epochs instead of n_epoch.
        """
        ramp = self.n_epoch if self.reg_ramp_epochs is None else self.reg_ramp_epochs
        w = self.current_epoch / ramp * self.increase_ratio
        if self.reg_weight_max is not None:
            w = min(w, self.reg_weight_max)
        return w

    def load_fullres_cone(self, path_reco_fullres):
        """Full-res reconstruction R[T p] (input of f(y)), from 0_calculateStatsCone.py --save_dir."""
        volume = np.load(path_reco_fullres).astype(np.float32, copy=False)
        expected = (self.CONE_DETECTOR_ROWS, volume.shape[1], volume.shape[1])
        if volume.ndim != 3 or volume.shape != expected:
            raise ValueError(
                f"{path_reco_fullres}: full-res volume shape {volume.shape}, expected {expected} "
                f"(regenerate with 0_calculateStatsCone.py --save_dir)"
            )
        return volume

    def denoise_fullres_cone(self, volume, scan_id):
        """
        f(y): denoise every slice of the full-res volume with the CURRENT weights, no gradients,
        one slice per forward pass (larger batches are no faster; see time_cone_fullres_denoise.py).
        Same preprocessing as the training input: normalize_cone, reflect-pad to 32, unpad.
        Returns un-normalized (physical units) float32 numpy array, same shape as volume.
        """
        mean, std = self.cone_scan_stats(scan_id)
        denoised = np.empty_like(volume)
        with torch.no_grad():
            for z in range(volume.shape[0]):
                x = torch.from_numpy(volume[z:z + 1]).to(self.device)[:, None]
                x = (x - mean) / std
                x_pad, pad = pad_to_divisible(x, 32)
                with self._step_autocast():
                    y = unpad_from_divisible(self(x_pad), pad)
                denoised[z] = (y.float() * std + mean)[0, 0].cpu().numpy()
        del x, x_pad, y
        return denoised

    def _tie_intensity_cone(self, thickness_m):
        """
        Projected thickness [angles, rows, cols] (metres, numpy, full-res pixels) -> intensity by
        TIE forward propagation (inverse of Paganin; single material, SI units), float32 numpy.
        The outer CONE_TIE_EDGE_ROWS rows are first replaced by the nearest inner row (see there).
        """
        PR = self.PR_params
        k = self.CONE_TIE_EDGE_ROWS
        t = torch.from_numpy(thickness_m).to(self.device, dtype=torch.float32)
        t = t.clone()
        t[:, :k] = t[:, k:k + 1]
        t[:, -k:] = t[:, -k - 1:-k]
        t = t[:, None]
        with torch.autocast(self.device.type, enabled=False):  # the Laplacian is a conv2d: keep float32
            intensity = propTIE_torch(
                delta=t * PR["delta"], beta=t * PR["beta"], energy=PR["energy"],
                distance=PR["z"] * 1e-3,                            # mm -> m
                px=PR["pixel_size"] * 1e-3 / self.factor,           # full-res object-plane pixel, m
                batch_size=t.shape[0], supersample=1, mode="TIE", use_float64=False,
            )[:, 0]
        out = intensity.float().cpu().numpy()
        del t, intensity
        return out

    def cone_reg_correction(self, volume, scan_id, masks, detector_offset_m, source_offset_m, tag="",
                            sample_offset_m=0.0):
        """
        Correction term of L_reg for one Neighbor realization (no gradients):
            exp_diff = normalize(R g1(R^-1 f(y))) - normalize(R g2(R^-1 f(y)))
        f(y): full-res volume denoised with the current weights; R^-1: cone forward projection
        (full-res geometry); g1/g2: this realization's masks; R: FDK in the training geometry.

        cone_reg_mode "upstream" (Neighbor2Inverse Eq. 7): subsample the forward-projected
        thickness directly, no Paganin.
        cone_reg_mode "mirrored": same operator order as the training pair R T g(p):
            exp_diff = normalize(R T g1(T^-1 R^-1 f(y))) - normalize(R T g2(T^-1 R^-1 f(y)))
        with T^-1 = TIE forward propagation (thickness -> intensity) and T = Paganin at half
        resolution, exactly as make_cone_pair. Subsampling and Paganin do not commute when
        neighbouring pixels differ (small detector PSF), so "upstream" mis-states the gap.

        Returns:
            exp_diff [half-res slices, y, x] float32 on self.device, in normalized units
            (the scan mean cancels, so this equals normalize_cone(C1) - normalize_cone(C2)).
        """
        mask1, mask2 = masks
        mean, std = self.cone_scan_stats(scan_id)
        n_projections = self.cone_n_projections
        detector_rows = self.CONE_DETECTOR_ROWS
        n_cols = volume.shape[2]

        # f(y) with the current weights
        denoised = self.denoise_fullres_cone(volume, scan_id)
        print(f"  diag {tag} reg     f(y): {summary_stats(denoised)}")
        torch.cuda.empty_cache()  # leave the GPU to ASTRA

        # R^-1: full-res geometry (factor 2 finer than the training geometry)
        cp = self.coneBeam_params
        forward = astra_cone_forward_from_volume(
            denoised,
            num_projections=n_projections,
            detector_rows=detector_rows,
            detector_cols=n_cols,
            total_rotation_deg=cp["total_rotation_deg"],
            source_origin_m=cp["source_origin_m"],
            origin_det_m=cp["origin_det_m"],
            true_pixel_size_m=cp["true_pixel_size_m"] / self.factor,
            rotation_offset_deg=cp.get("rotation_offset_deg"),
            horizontal_detector_offset_m=float(detector_offset_m),
            horizontal_source_offset_m=float(source_offset_m),
            horizontal_sample_offset_m=float(sample_offset_m),
        )
        del denoised

        # g1, g2: the realization's masks, applied to every angle as in make_cone_pair
        # ("mirrored": to the TIE-propagated intensities, then Paganin at half resolution)
        # Without phase retrieval the pair is R(-ln g(I)) = R g(-ln I), so the correction is exactly
        # R g(R^-1 f(y)): no TIE, no Paganin, for either cone_reg_mode.
        mirrored = self.cone_reg_mode == "mirrored" and self.doPhaseRetrieval
        f1 = np.empty((n_projections, detector_rows // 2, n_cols // 2), dtype=np.float32)
        f2 = np.empty_like(f1)
        i_min, i_max, n_unphys = np.inf, -np.inf, 0
        for start in range(0, n_projections, self.CONE_CHUNK_ANGLES):
            stop = min(start + self.CONE_CHUNK_ANGLES, n_projections)
            block = forward[start:stop]
            if mirrored:
                block = self._tie_intensity_cone(block)
                i_min, i_max = min(i_min, float(block.min())), max(i_max, float(block.max()))
                n_unphys += int(((block < 0) | (block > 1.5)).sum())
            chunk = torch.from_numpy(block).unsqueeze(0)
            f1[start:stop] = generate_subimages(chunk, mask1)[0].numpy()
            f2[start:stop] = generate_subimages(chunk, mask2)[0].numpy()
        del forward, chunk, block

        if mirrored:
            print(f"  diag {tag} reg     TIE intensity: min={i_min:.4f} max={i_max:.4f} "
                  f"unphysical (<0 or >1.5) fraction={n_unphys / (n_projections * detector_rows * n_cols):.2e}")
            f1 = self._paganin_thickness_m(f1)
            f2 = self._paganin_thickness_m(f2)

        # R: FDK in the training geometry
        c1 = self.reconstruct_cone(torch.from_numpy(f1), detector_offset_m=detector_offset_m,
                                   source_offset_m=source_offset_m,
                                   sample_offset_m=sample_offset_m).to(self.device)
        del f1
        c2 = self.reconstruct_cone(torch.from_numpy(f2), detector_offset_m=detector_offset_m,
                                   source_offset_m=source_offset_m,
                                   sample_offset_m=sample_offset_m).to(self.device)
        del f2

        exp_diff = (c1 - c2) / std
        del c1, c2
        torch.cuda.empty_cache()

        central = exp_diff[self.cone_slice_indices(exp_diff.shape[0])]
        print(
            f"  diag {tag} reg     exp_diff (central slices): mean={float(central.mean()):+.5f} "
            f"rms={float(central.pow(2).mean().sqrt()):.5f} max_abs={float(central.abs().max()):.4f}"
        )
        del central
        return exp_diff

    def _grad_norm(self):
        """
        Total L2 norm of all parameter gradients (same quantity clip_grad_norm_ reports).
        Read-only diagnostic: gradients are not modified.
        """
        norms = [
            p.grad.detach().float().norm(2)
            for p in self.parameters()
            if p.grad is not None
        ]
        if not norms:
            return 0.0
        return float(torch.linalg.vector_norm(torch.stack(norms), 2))

    def _flat_params(self):
        """All parameters as one detached float32 vector (diagnostic snapshot)."""
        return torch.cat([p.detach().reshape(-1).float() for p in self.parameters()])

    def _output_bias(self):
        """Scalar bias of the U-Net's final 1x1 conv (nin_c), or NaN if unavailable."""
        nin_c = getattr(self.network, "nin_c", None)
        if nin_c is None or nin_c.bias is None:
            return float("nan")
        return float(nin_c.bias.detach().float().reshape(-1)[0])

    def _save_snapshot(self, update_step, optimizer, batch_sub1, batch_sub2, info):
        """
        Diagnostic snapshot taken right before optimizer update `update_step` (the update whose
        log line reads step=<update_step>): network weights, Adam state and gradients as they were
        when that line's loss was computed, plus the input/target batch the update used.
        """
        snap_dir = self.snapshot_dir
        if snap_dir is None:
            log_dir = getattr(self.trainer, "log_dir", None) if self._trainer is not None else None
            snap_dir = os.path.join(log_dir or ".", "snapshots")
        os.makedirs(snap_dir, exist_ok=True)

        opt = getattr(optimizer, "optimizer", optimizer)  # unwrap LightningOptimizer
        path = os.path.join(snap_dir, f"snapshot_step{update_step:06d}.pt")
        torch.save(
            {
                "update_step": update_step,
                "note": "weights, optimizer state and grads are BEFORE this update; "
                        "input/target are the normalized batch this update used",
                "network_state_dict": {
                    k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()
                },
                "optimizer_state_dict": opt.state_dict(),
                "grads": {
                    n: p.grad.detach().cpu().clone()
                    for n, p in self.network.named_parameters()
                    if p.grad is not None
                },
                "input": batch_sub1.detach().float().cpu(),
                "target": batch_sub2.detach().float().cpu(),
                **info,
            },
            path,
        )
        print(f"  snapshot saved before update {update_step}: {path}")

    def _step_autocast(self):
        """
        Autocast context for ONE optimizer step: same settings as the active (Lightning)
        autocast, but with the weight cache disabled.

        Lightning runs the whole training_step inside one autocast context. Autocast caches
        the low-precision copy of each weight on first use and does not refresh it after
        optimizer.step() updates the weights in place, so without this every forward/backward
        in a scan pass would use the weights from the pass's first update.
        """
        if self.device.type == "cuda" and torch.is_autocast_enabled():
            return torch.autocast("cuda", dtype=torch.get_autocast_gpu_dtype(), cache_enabled=False)
        if self.device.type == "cpu" and torch.is_autocast_cpu_enabled():
            return torch.autocast("cpu", dtype=torch.get_autocast_cpu_dtype(), cache_enabled=False)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------
    # EMA of the weights (ema_decays)
    # ------------------------------------------------------------------

    @staticmethod
    def ema_tag(decay):
        """Name used for one EMA in logs, metric keys and folders: 0.996 -> 'ema0p996'."""
        return "ema" + f"{decay:g}".replace(".", "p")

    def ema_ready(self):
        """Decays whose EMA exists, i.e. at least one update has been averaged (not before training)."""
        return [b for b in self.ema_decays if b in self._ema]

    def _ema_update(self):
        """
        After every optimizer step: e_t = e_(t-1) + w_t (theta_t - e_(t-1)), w_t = (1 - b) / (1 - b^t).
        This is the bias-corrected EMA (as in Adam), so e_1 = theta_1 and the early average is not
        pulled towards the initial weights; w_t falls to 1 - b after a few time constants (1 / (1 - b)
        updates). float32, no gradients; does not touch the raw weights or any random state.
        """
        if not self.ema_decays:
            return
        self._ema_steps += 1
        t = self._ema_steps
        with torch.no_grad():
            params = list(self.named_parameters())
            for b in self.ema_decays:
                ema = self._ema.get(b)
                if ema is None:
                    if t != 1:
                        raise RuntimeError(f"EMA {b} missing at update {t} (checkpoint without it?)")
                    self._ema[b] = {n: p.detach().float().clone() for n, p in params}
                    continue
                w = (1.0 - b) / (1.0 - b ** t)
                for n, p in params:
                    if ema[n].device != p.device:  # restored from a checkpoint on the CPU
                        ema[n] = ema[n].to(p.device)
                    ema[n].lerp_(p.detach().float(), w)

    @contextlib.contextmanager
    def ema_weights(self, decay):
        """
        Temporarily load the EMA weights for `decay` into the network; the raw weights are restored
        bit-exactly on exit (also after an error). The optimizer state is untouched.
        Inside an autocast context with the weight cache on (e.g. Lightning's validation_step), wrap
        the forward in self._step_autocast(): a cached low-precision copy would otherwise keep using
        the raw weights.
        """
        ema = self._ema[decay]
        params = list(self.named_parameters())
        with torch.no_grad():
            backup = [p.detach().clone() for _, p in params]
            for n, p in params:
                p.copy_(ema[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for (_, p), saved in zip(params, backup):
                    p.copy_(saved)
            del backup

    def on_save_checkpoint(self, checkpoint):
        """Store the EMA weights next to the raw state_dict (same parameter names, so either loads)."""
        if self._ema:
            checkpoint["ema"] = {
                "steps": self._ema_steps,
                "weights": {
                    self.ema_tag(b): {"decay": b,
                                      "state_dict": {n: t.detach().cpu().clone() for n, t in e.items()}}
                    for b, e in self._ema.items()
                },
            }

    def on_load_checkpoint(self, checkpoint):
        """Resume the EMAs from a checkpoint (Lightning resume). The configured decays must match."""
        saved = checkpoint.get("ema")
        if not self.ema_decays:
            return
        if saved is None:
            raise ValueError("ema_decays is set but the checkpoint has no EMA weights")
        decays = sorted(v["decay"] for v in saved["weights"].values())
        if decays != sorted(self.ema_decays):
            raise ValueError(f"checkpoint EMA decays {decays} != configured {sorted(self.ema_decays)}")
        self._ema = {v["decay"]: dict(v["state_dict"]) for v in saved["weights"].values()}
        self._ema_steps = int(saved["steps"])

    def _cone_train_update(self, optimizer, batch_sub1, batch_sub2, batch_exp, reg_weight,
                           scan_id, realization_idx, batch_number, slice_indices,
                           losses, losses_nei, losses_reg):
        """
        This function defines one complete learning step
        One cone optimizer update on normalised [B, 1, H, W] batches (batch_exp: L_reg correction or
        None), with the per-update diagnostics. realization_idx 0 = mixed batch (several masks).
        """
        noisy_inpt, pad = pad_to_divisible(batch_sub1, 32) # pad the input to make sure images line up after subsampling and upscaling steps

        optimizer.zero_grad() # remove gradients from previous update 

        # Fresh autocast context per update, so the forward uses the current weights.
        with self._step_autocast(): # update chached weights at the beginning of every forward pass
            noisy_output = unpad_from_divisible(self(noisy_inpt), pad) # self(noisy_inpt) runs the input through the network: f(g1(y))
            if self.regularizer:
                # Upstream: loss = Lambda1*L_Nei + Lambda2*w*L_reg; exp_diff carries no gradient.
                diff = noisy_output.float() - batch_sub2.float() # f(g1(y)) - g2(y)
                if self.loss_type == "l1":
                    loss_nei = torch.mean(torch.abs(diff))               # L_Nei (L1)
                    loss_reg = torch.mean(torch.abs(diff - batch_exp))   # L_reg (L1)
                else:
                    loss_nei = torch.mean(diff ** 2)                 # L_Nei
                    loss_reg = torch.mean((diff - batch_exp) ** 2)   # L_reg
                loss = self.Lambda1 * loss_nei + self.Lambda2 * reg_weight * loss_reg
                del diff
            elif self.loss_type == "l1":
                loss = torch.mean(torch.abs(noisy_output.float() - batch_sub2.float()))  # L1
            else:
                loss = self.loss(noisy_output, batch_sub2)       # MSE (same as loss_nei above)
            self.manual_backward(loss)                           # backpropagation
        grad_norm = self._grad_norm()  # before the step (and before any clipping)
        clipped = False
        if self.grad_clip_norm is not None and np.isfinite(grad_norm) and grad_norm > self.grad_clip_norm:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip_norm)
            clipped = True

        # Output decomposition for this batch (same output the loss used):
        # loss = err_mean**2 + err_std**2; res = what the network changed.
        with torch.no_grad():
            out_f = noisy_output.detach().float()
            err = out_f - batch_sub2.float()
            res = out_f - batch_sub1.float()
            err_mean, err_std = float(err.mean()), float(err.std(correction=0))
            res_mean, res_std = float(res.mean()), float(res.std(correction=0))
            del out_f, err, res
        out_bias = self._output_bias()  # before the update

        # global_step counts completed updates, so this is update number global_step + 1.
        if (self.global_step + 1) in self.snapshot_steps:
            self._save_snapshot(
                update_step=self.global_step + 1,
                optimizer=optimizer,
                batch_sub1=batch_sub1,
                batch_sub2=batch_sub2,
                info={
                    "epoch": self.current_epoch,
                    "scan_id": scan_id,
                    "realization": realization_idx,
                    "batch": batch_number,
                    "slice_indices": slice_indices.detach().cpu(),
                    "loss": float(loss.detach()),
                },
            )

        params_before = self._flat_params()
        optimizer.step()                        # update the weights based on gradients from backprop
        with torch.no_grad():
            dtheta = float(torch.linalg.vector_norm(self._flat_params() - params_before))
        del params_before
        self._ema_update()                      # EMA of the weights (no-op unless ema_decays is set)

        losses.append(loss.detach())    # record the loss for that step (these are averaged over 24 steps)
        reg_msg = ""
        if self.regularizer:
            losses_nei.append(loss_nei.detach())
            losses_reg.append(loss_reg.detach())
            reg_msg = f" nei={loss_nei.item():.6f} reg={loss_reg.item():.6f} w={reg_weight:.4f}"
            del loss_nei, loss_reg

        # Per-update diagnostics (grep "update e<epoch> <scan>" in the .out file).
        loss_value = loss.item()
        flag = "" if np.isfinite(loss_value) and np.isfinite(grad_norm) else "  NON-FINITE"
        if clipped:
            flag += f"  CLIPPED (to {self.grad_clip_norm:g})"
        print(
            f"  update e{self.current_epoch} {scan_id} "
            f"r{realization_idx} b{batch_number}: "
            f"step={self.global_step} loss={loss_value:.6f}{reg_msg} "
            f"grad_norm={grad_norm:.4e} "
            f"err_mean={err_mean:+.4f} err_std={err_std:.4f} "
            f"res_mean={res_mean:+.4f} res_std={res_std:.4f} "
            f"bias={out_bias:+.5f} dtheta={dtheta:.3e}{flag}"
        )

    def training_step_cone(self, batch, batch_idx):
        path_proj, scan_id, detector_offset_m, source_offset_m, path_reco_fullres, sample_offset_m = \
            self._unpack_cone_batch(batch)

        print(
            f"Cone geometry for {scan_id}: "
            f"detector={detector_offset_m} m, "
            f"source={source_offset_m} m"
            + (f", sample={sample_offset_m} m" if sample_offset_m else "")
        )

        num_realizations = self.cone_num_realizations
        mini_batch_size = self.cone_mini_batch_size
        use_all = self.cone_slices_per_realization == "all"
        mix = self.cone_mix_realizations

        if use_all:
            # Every realization trains on all central slices, each in its own random order.
            central = self.cone_slice_indices(self.CONE_DETECTOR_ROWS // 2)
            slice_groups = [central[torch.randperm(central.numel(), device=self.device)]
                            for _ in range(num_realizations)]
        else:
            # Default: 192 central half-res slices, shuffled into non-overlapping groups (4 x 48).
            slice_groups = self.cone_training_slice_groups()

        print(
            f"Cone training for {scan_id}: "
            f"{sum(g.numel() for g in slice_groups)} slices across "
            f"{num_realizations} Neighbor realizations"
            + (f" (slices per realization: {self.cone_slices_per_realization}, mixed batches)" if mix
               else (f" (slices per realization: all)" if use_all else ""))
        )

        optimizer = self.optimizers()
        losses = []
        losses_nei, losses_reg, reg_weight = None, None, None

        # L_reg (upstream schedule; computed from epoch 0 even though its weight is 0 there).
        if self.regularizer:
            reg_weight = self.cone_reg_weight()
            losses_nei, losses_reg = [], []
            fullres_volume = self.load_fullres_cone(path_reco_fullres)  # f(y) input, reused by all realizations
            print(f"Cone L_reg for {scan_id}: weight={reg_weight:.4f}, full-res input {fullres_volume.shape}")

        if mix:
            margin = self.CONE_SLICE_MARGIN
            store = []  # per realization: normalised central g1, g2 (and exp_diff), on self.device

        with h5py.File(path_proj, "r") as f:
            data = f["images"]

            for realization_idx, slice_group in enumerate(slice_groups, start=1):
                print(
                    f"Cone realization {realization_idx}/"
                    f"{num_realizations} for {scan_id}: "
                    f"{slice_group.numel()} slices"
                )

                # Fresh Neighbor mask for this realization.
                tag = f"e{self.current_epoch} {scan_id} r{realization_idx}"
                if self.regularizer:
                    reco_sub1, reco_sub2, masks = self.make_cone_pair(
                        data, detector_offset_m, source_offset_m, tag=tag, return_masks=True,
                        sample_offset_m=sample_offset_m,
                    )
                    # Correction term with the weights at the start of this realization
                    # (mixed batches: of the scan), reused (as a constant) by its updates.
                    exp_diff = self.cone_reg_correction(
                        fullres_volume, scan_id, masks, detector_offset_m, source_offset_m, tag=tag,
                        sample_offset_m=sample_offset_m,
                    )
                    del masks
                else:
                    reco_sub1, reco_sub2 = self.make_cone_pair(             # make the two reconstructed half-res volumes
                        data, detector_offset_m, source_offset_m, tag=tag,
                        sample_offset_m=sample_offset_m,
                    )

                # Network-independent check of this realization's training pairs:
                # identity_mse is the loss an identity network would get on its slices.
                with torch.no_grad():
                    pair1 = self.normalize_cone(reco_sub1[slice_group], scan_id).float()
                    pair2 = self.normalize_cone(reco_sub2[slice_group], scan_id).float()
                    identity_mse = float(((pair1 - pair2) ** 2).mean())
                    print(f"  diag {tag} norm    g1: {summary_stats(pair1)}")
                    print(f"  diag {tag} norm    g2: {summary_stats(pair2)}")
                    print(f"  diag {tag} pair identity_mse={identity_mse:.6f}")
                    del pair1, pair2

                if mix:
                    # Keep only what the mixed updates need: normalised central slices (index = slice - margin).
                    central = self.cone_slice_indices(reco_sub1.shape[0])
                    entry = {
                        "g1": self.normalize_cone(reco_sub1[central], scan_id),
                        "g2": self.normalize_cone(reco_sub2[central], scan_id),
                        "slices": slice_group,
                    }
                    if self.regularizer:
                        entry["exp"] = exp_diff[central]
                    store.append(entry)
                else:
                    # Train only on this realization's assigned slices.
                    for start in range(0, slice_group.numel(), mini_batch_size):
                        slice_indices = slice_group[start:start + mini_batch_size]

                        batch_sub1 = self.normalize_cone(reco_sub1[slice_indices], scan_id).unsqueeze(1) # pytorch expects [batch size, channels (1), height, width]
                        batch_sub2 = self.normalize_cone(reco_sub2[slice_indices], scan_id).unsqueeze(1) # these lines add the channel dimension and apply normalisation
                        batch_exp = exp_diff[slice_indices].unsqueeze(1) if self.regularizer else None

                        self._cone_train_update(
                            optimizer, batch_sub1, batch_sub2, batch_exp, reg_weight,
                            scan_id, realization_idx, start // mini_batch_size + 1, slice_indices,
                            losses, losses_nei, losses_reg,
                        )

                # We no longer need this realization's volumes.
                del reco_sub1, reco_sub2
                if self.regularizer:
                    del exp_diff
                torch.cuda.empty_cache()

        if mix:
            # Every (realization, slice) sample once, in one random order: mini-batches mix masks.
            sample_r = torch.cat([torch.full((e["slices"].numel(),), r, dtype=torch.long, device=self.device)
                                  for r, e in enumerate(store)])
            sample_s = torch.cat([e["slices"] for e in store])
            order = torch.randperm(sample_r.numel(), device=self.device)
            sample_r, sample_s = sample_r[order], sample_s[order]
            print(f"Cone mixed training for {scan_id}: {sample_r.numel()} samples from {len(store)} realizations")
            for start in range(0, sample_r.numel(), mini_batch_size):
                rs = sample_r[start:start + mini_batch_size].tolist()
                ss = sample_s[start:start + mini_batch_size]
                pos = (ss - margin).tolist()
                batch_sub1 = torch.stack([store[r]["g1"][p] for r, p in zip(rs, pos)]).unsqueeze(1)
                batch_sub2 = torch.stack([store[r]["g2"][p] for r, p in zip(rs, pos)]).unsqueeze(1)
                batch_exp = (torch.stack([store[r]["exp"][p] for r, p in zip(rs, pos)]).unsqueeze(1)
                             if self.regularizer else None)
                self._cone_train_update(
                    optimizer, batch_sub1, batch_sub2, batch_exp, reg_weight,
                    scan_id, 0, start // mini_batch_size + 1, ss,
                    losses, losses_nei, losses_reg,
                )
            del store, sample_r, sample_s, order
            torch.cuda.empty_cache()

        if self.regularizer:
            del fullres_volume

        mean_loss = torch.stack(losses).mean()
        print(
            f"Cone U-Net training for {scan_id}: "
            f"updates={len(losses)}, "
            f"mean_loss={float(mean_loss):.6f}"
        )

        self.log(
            "train_loss",
            mean_loss,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
            batch_size=1,
        )

        if self.regularizer:
            mean_nei = torch.stack(losses_nei).mean()
            mean_reg = torch.stack(losses_reg).mean()
            print(
                f"Cone U-Net training for {scan_id}: L_Nei={float(mean_nei):.6f} "
                f"L_reg={float(mean_reg):.6f} weight={reg_weight:.4f}"
            )
            # Upstream names: train_loss1 = L_Nei, train_loss2 = weight * L_reg.
            self.log("train_loss1", mean_nei, on_epoch=True, sync_dist=True, batch_size=1)
            self.log("train_loss2", reg_weight * mean_reg, on_epoch=True, sync_dist=True, batch_size=1)
            self.log("train_loss_reg_raw", mean_reg, on_epoch=True, sync_dist=True, batch_size=1)
            self.log("reg_weight", float(reg_weight), on_epoch=True, sync_dist=True, batch_size=1)

        return mean_loss

    def validation_step_cone(self, batch, batch_idx):
        path_proj, scan_id, detector_offset_m, source_offset_m, path_reco_fullres, sample_offset_m = \
            self._unpack_cone_batch(batch)

        print(
            f"Cone geometry for {scan_id}: "
            f"detector={detector_offset_m} m, "
            f"source={source_offset_m} m"
            + (f", sample={sample_offset_m} m" if sample_offset_m else "")
        )

        # Fixed seed per validation scan: the same mask every epoch, so changes
        # in val_loss reflect the model rather than a new mask draw.
        val_generator = torch.Generator(device="cpu")
        val_generator.manual_seed(self.val_mask_seed + batch_idx)

        tag = f"e{self.current_epoch} {scan_id} val"
        with h5py.File(path_proj, "r") as f:
            if self.regularizer:
                reco_sub1, reco_sub2, masks = self.make_cone_pair(
                    f["images"], detector_offset_m, source_offset_m, generator=val_generator,
                    tag=tag, return_masks=True, sample_offset_m=sample_offset_m,
                )
            else:
                reco_sub1, reco_sub2 = self.make_cone_pair(
                    f["images"], detector_offset_m, source_offset_m, generator=val_generator,
                    tag=tag, sample_offset_m=sample_offset_m,
                )

        # Same 192 central slices as training.
        slice_indices = self.cone_slice_indices(reco_sub1.shape[0])

        if self.regularizer:
            # Same mask as the validation pair, current weights for f(y).
            fullres_volume = self.load_fullres_cone(path_reco_fullres)
            exp_diff = self.cone_reg_correction(
                fullres_volume, scan_id, masks, detector_offset_m, source_offset_m, tag=tag,
                sample_offset_m=sample_offset_m,
            )[slice_indices]
            del fullres_volume, masks

        reco_sub1 = self.normalize_cone(reco_sub1[slice_indices], scan_id)
        reco_sub2 = self.normalize_cone(reco_sub2[slice_indices], scan_id)

        print(
            f"Cone validation for {scan_id}: {slice_indices.numel()} slices, "
            f"g1={tuple(reco_sub1.shape)}, g2={tuple(reco_sub2.shape)}"
        )

        # Mini-batched forward passes; accumulate an element-weighted mean so the
        # result equals the MSE over all slices regardless of the batch split.
        sq_err_sum = 0.0
        abs_err_sum = 0.0   # loss_type 'l1' only
        reg_err_sum = 0.0
        n_elements = 0
        l1 = self.loss_type == "l1"

        for start in range(0, reco_sub1.shape[0], self.val_batch_size):
            batch_sub1 = reco_sub1[start:start + self.val_batch_size].unsqueeze(1)
            batch_sub2 = reco_sub2[start:start + self.val_batch_size].unsqueeze(1)

            noisy_inpt, pad = pad_to_divisible(batch_sub1, 32)
            noisy_output = unpad_from_divisible(self(noisy_inpt), pad)

            diff = noisy_output.float() - batch_sub2.float()
            sq_err_sum += float((diff ** 2).sum())
            if l1:
                abs_err_sum += float(diff.abs().sum())
            if self.regularizer:
                batch_exp_diff = exp_diff[start:start + self.val_batch_size].unsqueeze(1)
                if l1:
                    reg_err_sum += float((diff - batch_exp_diff).abs().sum())
                else:
                    reg_err_sum += float(((diff - batch_exp_diff) ** 2).sum())
            n_elements += batch_sub2.numel()
            del diff
        nei_err_sum = abs_err_sum if l1 else sq_err_sum   # L_Nei in the training loss

        if self.regularizer:
            # Upstream validation: weight fixed at 1, val_loss = Lambda1*L_Nei + Lambda2*L_reg.
            loss_nei = nei_err_sum / n_elements
            loss_reg = reg_err_sum / n_elements
            loss = torch.tensor(self.Lambda1 * loss_nei + self.Lambda2 * loss_reg, device=self.device)
            del exp_diff
            print(
                f"Cone validation loss for {scan_id}: {float(loss):.6f} "
                f"(L_Nei={loss_nei:.6f}, L_reg={loss_reg:.6f})"
            )
            self.log("val_loss1", loss_nei, on_epoch=True, sync_dist=True, batch_size=1)
            self.log("val_loss2", loss_reg, on_epoch=True, sync_dist=True, batch_size=1)
        else:
            loss = torch.tensor(nei_err_sum / n_elements, device=self.device)
            print(f"Cone validation loss for {scan_id}: {float(loss):.6f}")
        if l1:
            # MSE L_Nei on the same pair: comparable with MSE runs' val_loss1 / L_Nei.
            print(f"Cone validation MSE L_Nei for {scan_id}: {sq_err_sum / n_elements:.6f}")
            self.log("val_loss1_mse", sq_err_sum / n_elements, on_epoch=True, sync_dist=True, batch_size=1)

        self.log(
            "val_loss",
            loss,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
            batch_size=1,
        )

        # EMA weights: L_Nei on the same validation pair (no L_reg: its correction would need a
        # full-res denoise, forward projection and FDK per EMA). Not used for the LR scheduler or
        # checkpoint selection, which stay on the raw val_loss above.
        for decay in self.ema_ready():
            sq_err_ema = 0.0
            abs_err_ema = 0.0
            with self.ema_weights(decay):
                for start in range(0, reco_sub1.shape[0], self.val_batch_size):
                    batch_sub1 = reco_sub1[start:start + self.val_batch_size].unsqueeze(1)
                    batch_sub2 = reco_sub2[start:start + self.val_batch_size].unsqueeze(1)
                    noisy_inpt, pad = pad_to_divisible(batch_sub1, 32)
                    with self._step_autocast():  # no weight cache, so the swapped-in EMA weights are used
                        noisy_output = unpad_from_divisible(self(noisy_inpt), pad)
                    d_ema = noisy_output.float() - batch_sub2.float()
                    sq_err_ema += float((d_ema ** 2).sum())
                    if l1:
                        abs_err_ema += float(d_ema.abs().sum())
                    del d_ema
            loss_ema = (abs_err_ema if l1 else sq_err_ema) / n_elements
            print(f"Cone EMA validation for {scan_id} (decay {decay:g}, {self._ema_steps} updates): "
                  f"L_Nei={loss_ema:.6f}" + (f" (L1), L_Nei_mse={sq_err_ema / n_elements:.6f}" if l1 else ""))
            self.log(f"val_loss1_{self.ema_tag(decay)}", loss_ema, on_epoch=True, sync_dist=True, batch_size=1)
            if l1:
                self.log(f"val_loss1_mse_{self.ema_tag(decay)}", sq_err_ema / n_elements,
                         on_epoch=True, sync_dist=True, batch_size=1)

        return loss

    def training_step(self, batch, batch_idx):
        if self.coneBeam:
            return self.training_step_cone(batch, batch_idx)

        #load precalculated reconstructions for non-sparse sampling approach, reconstruct on the fly for sparse-sampling data
        if len(batch) == 3:
            noisy, pos, exptime = batch
        elif len(batch) == 4 and self.sparseSampling > 1:
            noisy, noisyPR, pos, exptime = batch
        else:
            noisy, reco, pos, exptime = batch

        # Move constants outside the loop
        n_angles = int(noisy.shape[1])
        angles = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]

        # Generate masks and subimages
        if self.subsampling == 'sinogram':
            noisy = noisy.swapaxes(1, 2)  # Inplace operation
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)

        if self.subsampling == 'sinogram':
            noisy_sub1 = noisy_sub1.swapaxes(1, 2)
            noisy_sub2 = noisy_sub2.swapaxes(1, 2)

        n_angles = int(noisy_sub1.shape[1])
        angles_backproj = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]

        if self.doPhaseRetrieval:
            if self.subsampling == 'sinogram':
                pixel_size = (self.pixel_size*2, self.pixel_size)
            else:
                pixel_size = self.pixel_size
            # perform phase retrieval on subimages and keep only the central slice
            middle_slice = self.n_slicesPR//(self.factor*2)
            noisy_sub1 = compute_paganin_batch(noisy_sub1.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            noisy_sub2 = compute_paganin_batch(noisy_sub2.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            torch.cuda.empty_cache()

        # Concatenate and swap axes for sinogram stack
        proj_sub_stack = torch.concat((noisy_sub1, noisy_sub2), axis=0)
        del noisy_sub1, noisy_sub2
        torch.cuda.empty_cache()
        sin_stack_phase = proj_sub_stack.swapaxes(1, 2)
        del proj_sub_stack
        torch.cuda.empty_cache()

        reco_sub = self.reconstruct(sin_stack_phase, angles=angles_backproj) / 2 #check out if this factor makes sense for other subsampling methods
        del sin_stack_phase
        torch.cuda.empty_cache()
        
        reco_sub1, reco_sub2 = reco_sub[:self.n_slices], reco_sub[self.n_slices:]
        del reco_sub
        torch.cuda.empty_cache()
        
        # Compute noisy output and target
        noisy_inpt, pad = pad_to_divisible(reco_sub1, 32)
        del reco_sub1
        torch.cuda.empty_cache()
        noisy_inpt = self.normalize(noisy_inpt, pos, exptime)
        noisy_output = self(noisy_inpt)
        noisy_output = unpad_from_divisible(noisy_output, pad)
        noisy_target = self.normalize(reco_sub2, pos, exptime)
        del noisy_inpt, reco_sub2, pad
        torch.cuda.empty_cache()

        if self.regularizer:
            #compute L_reg as in the paper
            #only tested for proj subsampling, for sino subsampling, this part probably needs some adjustments
            Lambda = self.current_epoch / self.n_epoch * self.increase_ratio     
            with torch.no_grad():
                if self.sparseSampling > 1:
                    reco = noisyPR[:, :, self.n_slicesPR//(self.factor*2)-1:self.n_slicesPR//(self.factor*2)].swapaxes(1, 2)
                    reco = self.normalize(self.reconstruct(reco, angles=angles), pos, exptime) 
                    del noisyPR
                    # Split and process original reconstructions

                if self.subsampling == 'sinogram':
                    reco_pad, pad = pad_to_divisible(reco, 32)
                    reco_denoised = unpad_from_divisible(self(reco_pad), pad)
                    reco_denoised = self.re_normalize(reco_denoised, pos, exptime)
                    del reco_pad, pad
                    torch.cuda.empty_cache()
                
                else:
                    reco1, reco2 = reco[:, :self.n_slices], reco[:, self.n_slices:]
                    del reco
                    reco1_pad, pad1 = pad_to_divisible(reco1, 32)
                    reco_denoised1 = unpad_from_divisible(self(reco1_pad), pad1)
                    del reco1_pad, pad1, reco1
                    torch.cuda.empty_cache()

                    reco2_pad, pad2 = pad_to_divisible(reco2, 32)
                    reco_denoised2 = unpad_from_divisible(self(reco2_pad), pad2)
                    del reco2_pad, pad2, reco2
                    torch.cuda.empty_cache()

                    # Concatenate denoised reconstructions
                    reco_denoised = self.re_normalize(
                        torch.concat((reco_denoised1, reco_denoised2), axis=0), pos, exptime
                    )
                    del reco_denoised1, reco_denoised2
                    torch.cuda.empty_cache()
                
                # Forward projection of denoised reconstruction
                forward_denoised = self.forward_proj(reco_denoised, angles=angles)
                del reco_denoised
                torch.cuda.empty_cache()
                forward_denoised = forward_denoised.swapaxes(0, 1)

            # Generate subimages for forward projection
            if self.subsampling == 'sinogram':
                forward_denoised = forward_denoised.swapaxes(1, 2)

            if self.doPhaseRetrieval and self.subsampling == 'projection':
                difference = self.n_slicesPR - self.n_slices*self.factor

                j = forward_denoised.shape[-1] * (difference // 2)
                k = forward_denoised.shape[-1] * (difference // 2 + self.n_slices*self.factor)
                mask1, mask2= mask1[j:k], mask2[j:k]
    
            # Generate subsampled forward projected images
            forward_denoised_sub1 = generate_subimages(forward_denoised, mask1)
            forward_denoised_sub2 = generate_subimages(forward_denoised, mask2)
            del forward_denoised, mask1, mask2
            torch.cuda.empty_cache()

            if self.subsampling == 'sinogram':
                forward_denoised_sub1 = forward_denoised_sub1.swapaxes(1, 2)
                forward_denoised_sub2 = forward_denoised_sub2.swapaxes(1, 2)
                
            proj_forward_sub_stack = torch.concat((forward_denoised_sub1, forward_denoised_sub2), axis=-2)
            del forward_denoised_sub1, forward_denoised_sub2
            torch.cuda.empty_cache()
            
            sin_stack_phase = proj_forward_sub_stack.swapaxes(1, 2)
            del proj_forward_sub_stack
            torch.cuda.empty_cache()

            # Backward projection
            backward_denoised_sub = self.normalize(self.reconstruct(sin_stack_phase, angles=angles_backproj) / (self.factor), pos, exptime)
            del sin_stack_phase
            torch.cuda.empty_cache()
            
            backward_denoised_sub1, backward_denoised_sub2 = (
                backward_denoised_sub[:, :self.n_slices],
                backward_denoised_sub[:, self.n_slices:],
            )
            del backward_denoised_sub
            torch.cuda.empty_cache()
            
            # Compute losses
            diff = noisy_output - noisy_target
            exp_diff = backward_denoised_sub1 - backward_denoised_sub2
            del backward_denoised_sub1, backward_denoised_sub2
            torch.cuda.empty_cache()
            loss1 = torch.mean(diff**2)
            loss2 = Lambda * torch.mean((diff - exp_diff)**2)
            del diff, exp_diff
            torch.cuda.empty_cache()
            loss = self.Lambda1 * loss1 + self.Lambda2 * loss2

            # Log losses
            self.log('train_loss1', loss1, on_epoch=True, sync_dist=True)
            self.log('train_loss2', loss2, on_epoch=True, sync_dist=True)
            del loss1, loss2
            torch.cuda.empty_cache()

        else:
            loss = self.loss(noisy_output, noisy_target)

        # Log final loss
        self.log('train_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if self.coneBeam:
            return self.validation_step_cone(batch, batch_idx)

        #load precalculated reconstructions for non-sparse sampling approach, reconstruct on the fly for sparse-sampling data
        if len(batch) == 3:
            noisy, pos, exptime = batch
        elif len(batch) == 4 and self.sparseSampling > 1:
            noisy, noisyPR, pos, exptime = batch
        else:
            noisy, reco, pos, exptime = batch

        # Move constants outside the loop
        n_angles = int(noisy.shape[1])
        angles = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]

        # Generate masks and subimages
        if self.subsampling == 'sinogram':
            noisy = noisy.swapaxes(1, 2)  # Inplace operation
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)

        if self.subsampling == 'sinogram':
            noisy_sub1 = noisy_sub1.swapaxes(1, 2)
            noisy_sub2 = noisy_sub2.swapaxes(1, 2)

        n_angles = int(noisy_sub1.shape[1])
        angles_backproj = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]

        if self.doPhaseRetrieval:
            if self.subsampling == 'sinogram':
                pixel_size = (self.pixel_size*2, self.pixel_size)
            else:
                pixel_size = self.pixel_size
            # perform phase retrieval on subimages and keep only the central slice
            middle_slice = self.n_slicesPR//(self.factor*2)
            noisy_sub1 = compute_paganin_batch(noisy_sub1.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            noisy_sub2 = compute_paganin_batch(noisy_sub2.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            torch.cuda.empty_cache()

        # Concatenate and swap axes for sinogram stack
        proj_sub_stack = torch.concat((noisy_sub1, noisy_sub2), axis=0)
        del noisy_sub1, noisy_sub2
        torch.cuda.empty_cache()
        sin_stack_phase = proj_sub_stack.swapaxes(1, 2)
        del proj_sub_stack
        torch.cuda.empty_cache()

        reco_sub = self.reconstruct(sin_stack_phase, angles=angles_backproj) / 2 #check out if this factor makes sense for other subsampling methods
        del sin_stack_phase
        torch.cuda.empty_cache()
        
        reco_sub1, reco_sub2 = reco_sub[:self.n_slices], reco_sub[self.n_slices:]
        del reco_sub
        torch.cuda.empty_cache()
        
        # Compute noisy output and target
        noisy_inpt, pad = pad_to_divisible(reco_sub1, 32)
        del reco_sub1
        torch.cuda.empty_cache()
        noisy_inpt = self.normalize(noisy_inpt, pos, exptime)
        noisy_output = self(noisy_inpt)
        noisy_output = unpad_from_divisible(noisy_output, pad)
        noisy_target = self.normalize(reco_sub2, pos, exptime)
        del noisy_inpt, reco_sub2, pad
        torch.cuda.empty_cache()

        if self.regularizer:
            #compute L_reg as in the paper
            #only tested for proj subsampling, for sino subsampling, this part probably needs some adjustments
            Lambda = 1 # No need to compute this while debugging
            with torch.no_grad():
                if self.sparseSampling > 1:
                    reco = noisyPR[:, :, self.n_slicesPR//(self.factor*2)-1:self.n_slicesPR//(self.factor*2)].swapaxes(1, 2)
                    reco = self.normalize(self.reconstruct(reco, angles=angles), pos, exptime) 
                    del noisyPR
                    # Split and process original reconstructions

                if self.subsampling == 'sinogram':
                    reco_pad, pad = pad_to_divisible(reco, 32)
                    reco_denoised = unpad_from_divisible(self(reco_pad), pad)
                    reco_denoised = self.re_normalize(reco_denoised, pos, exptime)
                    del reco_pad, pad
                    torch.cuda.empty_cache()
                
                else:
                    reco1, reco2 = reco[:, :self.n_slices], reco[:, self.n_slices:]
                    del reco
                    reco1_pad, pad1 = pad_to_divisible(reco1, 32)
                    reco_denoised1 = unpad_from_divisible(self(reco1_pad), pad1)
                    del reco1_pad, pad1, reco1
                    torch.cuda.empty_cache()

                    reco2_pad, pad2 = pad_to_divisible(reco2, 32)
                    reco_denoised2 = unpad_from_divisible(self(reco2_pad), pad2)
                    del reco2_pad, pad2, reco2
                    torch.cuda.empty_cache()

                    # Concatenate denoised reconstructions
                    reco_denoised = self.re_normalize(
                        torch.concat((reco_denoised1, reco_denoised2), axis=0), pos, exptime
                    )
                    del reco_denoised1, reco_denoised2
                    torch.cuda.empty_cache()
                
                # Forward projection of denoised reconstruction
                forward_denoised = self.forward_proj(reco_denoised, angles=angles)
                del reco_denoised
                torch.cuda.empty_cache()
                forward_denoised = forward_denoised.swapaxes(0, 1)

            # Generate subimages for forward projection
            if self.subsampling == 'sinogram':
                forward_denoised = forward_denoised.swapaxes(1, 2)

            if self.doPhaseRetrieval and self.subsampling == 'projection':
                difference = self.n_slicesPR - self.n_slices*self.factor

                j = forward_denoised.shape[-1] * (difference // 2)
                k = forward_denoised.shape[-1] * (difference // 2 + self.n_slices*self.factor)
                mask1, mask2= mask1[j:k], mask2[j:k]
    
            # Generate subsampled forward projected images
            forward_denoised_sub1 = generate_subimages(forward_denoised, mask1)
            forward_denoised_sub2 = generate_subimages(forward_denoised, mask2)
            del forward_denoised, mask1, mask2
            torch.cuda.empty_cache()

            if self.subsampling == 'sinogram':
                forward_denoised_sub1 = forward_denoised_sub1.swapaxes(1, 2)
                forward_denoised_sub2 = forward_denoised_sub2.swapaxes(1, 2)
                
            proj_forward_sub_stack = torch.concat((forward_denoised_sub1, forward_denoised_sub2), axis=-2)
            del forward_denoised_sub1, forward_denoised_sub2
            torch.cuda.empty_cache()
            
            sin_stack_phase = proj_forward_sub_stack.swapaxes(1, 2)
            del proj_forward_sub_stack
            torch.cuda.empty_cache()

            # Backward projection
            backward_denoised_sub = self.normalize(self.reconstruct(sin_stack_phase, angles=angles_backproj) / (self.factor), pos, exptime)
            del sin_stack_phase
            torch.cuda.empty_cache()
            
            backward_denoised_sub1, backward_denoised_sub2 = (
                backward_denoised_sub[:, :self.n_slices],
                backward_denoised_sub[:, self.n_slices:],
            )
            del backward_denoised_sub
            torch.cuda.empty_cache()
            
            # Compute losses
            diff = noisy_output - noisy_target
            exp_diff = backward_denoised_sub1 - backward_denoised_sub2
            del backward_denoised_sub1, backward_denoised_sub2
            torch.cuda.empty_cache()
            loss1 = torch.mean(diff**2)
            loss2 = Lambda * torch.mean((diff - exp_diff)**2)
            del diff, exp_diff
            torch.cuda.empty_cache()
            loss = self.Lambda1 * loss1 + self.Lambda2 * loss2

            # Log losses
            self.log('val_loss1', loss1, on_epoch=True, sync_dist=True)
            self.log('val_loss2', loss2, on_epoch=True, sync_dist=True)
            del loss1, loss2
            torch.cuda.empty_cache()

        else:
            loss = self.loss(noisy_output, noisy_target)

        # Log final loss
        self.log('val_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
        return loss

    def get_train_images(self, batch, batch_idx):
        '''
        Function for debugging. Does the same things as the training_step/validation_step function, but returns the images
        '''
        #load precalculated reconstructions for non-sparse sampling approach, reconstruct on the fly for sparse-sampling data
        print('batch length:', len(batch))
        if len(batch) == 3:
            noisy, pos, exptime = batch
            print('noisy shape:', noisy.shape, 'pos:', pos, 'exptime:', exptime)
        elif len(batch) == 4 and self.sparseSampling > 1:
            noisy, noisyPR, pos, exptime = batch
            print('noisy shape:', noisy.shape, 'noisyPR shape:', noisyPR.shape, 'pos:', pos, 'exptime:', exptime)
        else:
            noisy, reco, pos, exptime = batch
            print('noisy shape:', noisy.shape, 'reco shape:', reco.shape, 'pos:', pos, 'exptime:', exptime)

        # Move constants outside the loop
        n_angles = int(noisy.shape[1])
        angles = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]
        print(n_angles, angles.shape)

        # Generate masks and subimages
        if self.subsampling == 'sinogram':
            noisy = noisy.swapaxes(1, 2)  # Inplace operation
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)

        if self.subsampling == 'sinogram':
            noisy_sub1 = noisy_sub1.swapaxes(1, 2)
            noisy_sub2 = noisy_sub2.swapaxes(1, 2)

        print('noisy_sub1 shape:', noisy_sub1.shape, 'noisy_sub2 shape:', noisy_sub2.shape)

        n_angles = int(noisy_sub1.shape[1])
        angles_backproj = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]

        if self.doPhaseRetrieval:
            if self.subsampling == 'sinogram':
                pixel_size = (self.pixel_size*2, self.pixel_size)
            else:
                pixel_size = self.pixel_size
            # perform phase retrieval on subimages and keep only the central slice
            middle_slice = self.n_slicesPR//(self.factor*2)
            print(middle_slice)
            noisy_sub1 = compute_paganin_batch(noisy_sub1.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            noisy_sub2 = compute_paganin_batch(noisy_sub2.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            torch.cuda.empty_cache()

        print('noisy_sub1 pr shape:', noisy_sub1.shape, 'noisy_sub2 pr shape:', noisy_sub2.shape)

        # Concatenate and swap axes for sinogram stack
        proj_sub_stack = torch.concat((noisy_sub1, noisy_sub2), axis=0)
        torch.cuda.empty_cache()
        sin_stack_phase = proj_sub_stack.swapaxes(1, 2)
        torch.cuda.empty_cache()


        reco_sub = self.reconstruct(sin_stack_phase, angles=angles_backproj) / 2 #check out if this factor makes sense for other subsampling methods
        torch.cuda.empty_cache()
        
        reco_sub1, reco_sub2 = reco_sub[:self.n_slices], reco_sub[self.n_slices:]
        torch.cuda.empty_cache()
        print('reco_sub shape', reco_sub.shape, 'reco_sub1 shape:', reco_sub1.shape, 'reco_sub2 shape:', reco_sub2.shape)
        # Compute noisy output and target
        noisy_inpt, pad = pad_to_divisible(reco_sub1, 32)
        torch.cuda.empty_cache()
        noisy_inpt = self.normalize(noisy_inpt, pos, exptime)
        noisy_output = self(noisy_inpt)
        noisy_output = unpad_from_divisible(noisy_output, pad)
        noisy_target = self.normalize(reco_sub2, pos, exptime)
        torch.cuda.empty_cache()

        if self.regularizer:
            #compute L_reg as in the paper
            #only tested for proj subsampling, for sino subsampling, this part probably needs some adjustments
            Lambda = 1 # No need to compute this while debugging
            with torch.no_grad():
                if self.sparseSampling > 1:
                    print("sparse recon")
                    reco = noisyPR[:, :, self.n_slicesPR//(self.factor*2)-1:self.n_slicesPR//(self.factor*2)].swapaxes(1, 2)
                    reco = self.normalize(self.reconstruct(reco, angles=angles), pos, exptime) 
                    # Split and process original reconstructions

                if self.subsampling == 'sinogram':
                    reco_pad, pad = pad_to_divisible(reco, 32)
                    reco_denoised = unpad_from_divisible(self(reco_pad), pad)
                    reco_denoised = self.re_normalize(reco_denoised, pos, exptime)
                    torch.cuda.empty_cache()
                
                else:
                    print('reco shape', reco.shape)
                    reco1, reco2 = reco[:, :self.n_slices], reco[:, self.n_slices:]
                    reco1_pad, pad1 = pad_to_divisible(reco1, 32)
                    reco_denoised1 = unpad_from_divisible(self(reco1_pad), pad1)
                    torch.cuda.empty_cache()

                    reco2_pad, pad2 = pad_to_divisible(reco2, 32)
                    reco_denoised2 = unpad_from_divisible(self(reco2_pad), pad2)
                    torch.cuda.empty_cache()

                    # Concatenate denoised reconstructions
                    reco_denoised = self.re_normalize(
                        torch.concat((reco_denoised1, reco_denoised2), axis=0), pos, exptime
                    )
                    torch.cuda.empty_cache()
                
                # Forward projection of denoised reconstruction
                forward_denoised = self.forward_proj(reco_denoised, angles=angles)
                torch.cuda.empty_cache()
                forward_denoised = forward_denoised.swapaxes(0, 1)

            # Generate subimages for forward projection
            if self.subsampling == 'sinogram':
                forward_denoised = forward_denoised.swapaxes(1, 2)

            print('Before adjusting: mask1 shape:', mask1.shape, 'mask2 shape:', mask2.shape)
            if self.doPhaseRetrieval and self.subsampling == 'projection':
                difference = self.n_slicesPR - self.n_slices*self.factor

                j = forward_denoised.shape[-1] * (difference // 2)
                k = forward_denoised.shape[-1] * (difference // 2 + self.n_slices*self.factor)
                print("diff", difference, j, k, "j_", (difference // 2), (difference // 2 + self.n_slices*self.factor))
                mask1, mask2= mask1[j:k], mask2[j:k]
            print('After adjusting: mask1 shape:', mask1.shape, 'mask2 shape:', mask2.shape)
   
            # Generate subsampled forward projected images
            forward_denoised_sub1 = generate_subimages(forward_denoised, mask1)
            forward_denoised_sub2 = generate_subimages(forward_denoised, mask2)
            torch.cuda.empty_cache()

            if self.subsampling == 'sinogram':
                forward_denoised_sub1 = forward_denoised_sub1.swapaxes(1, 2)
                forward_denoised_sub2 = forward_denoised_sub2.swapaxes(1, 2)
            print("concatenate")
            proj_forward_sub_stack = torch.concat((forward_denoised_sub1, forward_denoised_sub2), axis=-2)
            torch.cuda.empty_cache()
            print("make sinograms")
            sin_stack_phase = proj_forward_sub_stack.swapaxes(1, 2)
            torch.cuda.empty_cache()

            # Backward projection
            print("reconstruct sinogram shape:", sin_stack_phase.shape)
            backward_denoised_sub = self.normalize(self.reconstruct(sin_stack_phase, angles=angles_backproj) / (self.factor), pos, exptime)
            torch.cuda.empty_cache()
            print("split again. Recon shape:", backward_denoised_sub.shape)
            backward_denoised_sub1, backward_denoised_sub2 = (
                backward_denoised_sub[:, :self.n_slices],
                backward_denoised_sub[:, self.n_slices:],
            )
            torch.cuda.empty_cache()
            print('backward_denoised_sub1 shape:', backward_denoised_sub1.shape, 'backward_denoised_sub2 shape:', backward_denoised_sub2.shape)
            # Compute losses
            diff = noisy_output - noisy_target
            exp_diff = backward_denoised_sub1 - backward_denoised_sub2
            torch.cuda.empty_cache()
            loss1 = torch.mean(diff**2)
            loss2 = Lambda * torch.mean((diff - exp_diff)**2)
            torch.cuda.empty_cache()
            loss = self.Lambda1 * loss1 + self.Lambda2 * loss2

            # Log losses
            self.log('val_loss1', loss1, on_epoch=True, sync_dist=True)
            self.log('val_loss2', loss2, on_epoch=True, sync_dist=True)
            torch.cuda.empty_cache()
            return noisy, reco, noisy_sub1, noisy_sub2, reco_sub1, reco_sub2, noisy_inpt, noisy_output, noisy_target, reco_denoised, forward_denoised_sub1, forward_denoised_sub2, backward_denoised_sub1, backward_denoised_sub2, loss1, loss2, loss

        else:
            loss = self.loss(noisy_output, noisy_target)
            if len(batch) == 4:
                return noisy, reco, noisy_sub1, noisy_sub2, reco_sub1, reco_sub2, noisy_inpt, noisy_output, noisy_target, loss
            else:
                return noisy, noisy_sub1, noisy_sub2, reco_sub1, reco_sub2, noisy_inpt, noisy_output, noisy_target, loss

        # Log final loss
        self.log('val_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)

    def configure_optimizers(self):
        if self.optimizer_algo == "Adam":
            optimizer = torch.optim.Adam(self.network.parameters(), lr=self.lr, **self.optimizer_params)
        if self.optimizer_algo == "AdamW":
            optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, **self.optimizer_params)
        print('optimizer', optimizer)
        if self.scheduler_algo == "CosineAnnealingWarmRestarts":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "StepLR":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "MultiStepLR":
             scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=[
                    int(20 * self.n_epoch/100) - 1,
                    int(40 * self.n_epoch/100) - 1,
                    int(60 * self.n_epoch/100) - 1,
                    int(80 * self.n_epoch/100) - 1
                ],
                 **self.scheduler_params
            )
            
        return {
           'optimizer': optimizer,
           'lr_scheduler': scheduler, 
           'monitor': 'val_loss'}

    def reconstruct(self, sin_stack_phase, crop=True, angles=None, filter="ram-lak"):
            """
            Reconstructs input sinogram stack using Filtered Back Projection (FBP).
            
            This function performs FBP reconstruction on a stack of sinograms. It applies
            padding to handle edge effects and uses the Ram-Lak filter for reconstruction.
            
            Args:
                sin_stack_phase (torch.Tensor): Stack of phase-retrieved sinograms [num_slices, n_angles, det_count]
                crop (bool): Whether to crop the reconstructed image to original size. Defaults to True.
                angles (torch.Tensor): Angular positions in radians. Must match n_angles dimension of input.
                
            Returns:
                torch.Tensor: Stack of reconstructed slices [num_slices, height, width]
            
            Notes:
                - Uses the Ram-Lak filter for FBP reconstruction
                - Applies padding with cosine fade to reduce edge artifacts
                - Final image is cropped to match input dimensions if crop=True
            """
            # Store original size for final cropping
            #print('move tensor to device')
            final_size = sin_stack_phase.shape[-1]
            #print('sin stack phase shape', sin_stack_phase.shape)
            # Apply padding to handle edge effects
            npad = final_size // 2
            det_count = final_size + 2*npad
            image_size = det_count
            padded_sinogram = padding_width_only(sin_stack_phase, npad)
            
            # Create Radon transform operator
            radon = Radon(
                image_size, 
                angles, 
                det_spacing=1,  # Detector pixel spacing
                clip_to_circle=True,  # Restrict reconstruction to circular field of view
                det_count=det_count
            )
            
            # Apply Ram-Lak filter to padded sinogram
            if filter == None:
                filtered_sinogram = padded_sinogram
            else:
                filtered_sinogram = radon.filter_sinogram(padded_sinogram, filter_name=filter)
            
            # Apply backprojection step of FBP
            fbp_filtered = radon.backprojection(filtered_sinogram)

            if crop:
                fbp_filtered = crop_and_mask(fbp_filtered, crop_size=(final_size, final_size))

            return fbp_filtered

    def forward_proj(self, reco_stack, angles=None):
                """
                
                Forward Projects reconstruction into sinogram space.
                
                
                Args:
                    reco_stack_phase (torch.Tensor): Stack of reconstructions
                    angles (torch.Tensor): Angular positions in radians. 
                    
                Returns:
                    torch.Tensor: Stack of forward projected sinograms 
                
                """

                image_size = reco_stack.shape[-1]
                
                radon = Radon(
                    image_size, 
                    angles, 
                    det_spacing=1,  # Detector pixel spacing
                    clip_to_circle=True,  # Restrict reconstruction to circular field of view
                    det_count=image_size
                )
                
                sinogram = radon.forward(reco_stack)

                return sinogram.swapaxes(0, 2)
    

    def pad_to_divisible(self, image, divisor):
        """
        Pads a tensor so that its height and width (last two dimensions) are divisible by a specified number.

        Args:
            image (torch.Tensor): Input tensor of shape (..., H, W).
            divisor (int): The number to which height and width should be divisible.

        Returns:
            torch.Tensor: Padded tensor.
            tuple: A tuple containing the padding before and after for height and width.
        """
        height, width = image.shape[-2:]

        pad_height = (divisor - (height % divisor)) % divisor
        pad_width = (divisor - (width % divisor)) % divisor

        pad_before_height = pad_height // 2
        pad_after_height = pad_height - pad_before_height

        pad_before_width = pad_width // 2
        pad_after_width = pad_width - pad_before_width

        padding = (pad_before_width, pad_after_width, pad_before_height, pad_after_height)  # Left, Right, Top, Bottom
        padded_image = F.pad(image, padding, mode='reflect')

        return padded_image, (pad_before_height, pad_after_height, pad_before_width, pad_after_width)
    
    def unpad_from_divisible(self, padded_image, original_size):
        """
        Unpads a tensor to its original size after padding.

        Args:
            padded_image (torch.Tensor): Padded tensor of shape (..., H, W).
            original_size (tuple): A tuple containing the padding before and after for height and width.

        Returns:
            torch.Tensor: Unpadded tensor.
        """
        pad_before_height, pad_after_height, pad_before_width, pad_after_width = original_size
        unpadded_image = padded_image[..., pad_before_height:-pad_after_height, pad_before_width:-pad_after_width]
        return unpadded_image

    def normalize(self, inpt, pos, exptime):
        mean, std = self.df_stats[self.df_stats['filename'] == f'reco_{exptime[0]}_pos{pos[0]}'][['mean', 'std']].values[0]
        inpt = (inpt - float(mean)) / float(std)
        return inpt

    def re_normalize(self, inpt, pos, exptime):
        mean, std = self.df_stats[self.df_stats['filename'] == f'reco_{exptime[0]}_pos{pos[0]}'][['mean', 'std']].values[0]
        inpt = inpt*float(std) + float(mean)
        return inpt
    
    # Uncomment the following method to print gradient norms after each backward pass for debugging
    # def on_after_backward(self):
    #     for name, param in self.named_parameters():
    #         if param.grad is not None:
    #             print(f"{name}: {param.grad.norm()}")
    #         else:
    #             print(f"{name}: No gradient")


class Neighbor2InverseDataFidelity(pl.LightningModule):
    def __init__(self, 
                 network, 
                 LambdaN2N,
                 LambdaFidelity, 
                 n_epoch, 
                 lr, 
                 loss_type='mse', 
                 optimizer_algo='Adam', 
                 scheduler_algo='MultiStepLR', 
                 optimizer_params={}, 
                 scheduler_params={}, 
                df_stats_path = None,
                subsampling = 'projection',
                doPhaseRetrieval = False,
                PR_params = None,
                n_slices = 1,
                n_slicesPR = None,
                sparseSampling = 1,
                forwardProp = True,
                dataFidelity = True,
                virtualSinogram = True,
                ):
        
        super().__init__()
        self.network = network
        self.LambdaN2N = LambdaN2N
        self.LambdaFidelity = LambdaFidelity
        self.n_epoch = n_epoch
        self.lr = lr
        self.loss_type = loss_type
        self.optimizer_algo = optimizer_algo
        self.optimizer_params = optimizer_params
        self.scheduler_algo = scheduler_algo
        self.scheduler_params = scheduler_params
        if loss_type == 'mse':
            self.loss = torch.nn.MSELoss(reduction='mean')
        if loss_type == 'l1':
            self.loss =  torch.nn.L1Loss(reduction='mean')
        self.df_stats = pd.read_csv(df_stats_path)
        self.subsampling = subsampling
        self.n_slices = n_slices
        self.n_slicesPR = n_slicesPR
        self.forwardProp = forwardProp
        self.dataFidelity = dataFidelity
        if self.subsampling == 'sinogram':
            self.factor = 1
        else:
            self.factor = 2
        self.doPhaseRetrieval = doPhaseRetrieval
        self.virtualSinogram = virtualSinogram
        if self.doPhaseRetrieval:

            self.batchsizePR = PR_params['batchsizePR']
            self.beta = PR_params['beta']
            self.pixel_size = PR_params['pixel_size']
            self.wavelength = (12.398424 * 10**(-7)) / PR_params['energy']  # X-ray wavelength (mm)
            self.mu = 4 * np.pi * self.beta / self.wavelength  
            self.delta = PR_params['delta']  
            self.distance = PR_params['z']
            self.sigma = PR_params['delta'] / self.mu * PR_params['z']
            self.energy = PR_params['energy']

        self.sparseSampling = sparseSampling

    def forward(self, x):
        return self.network(x)

    def training_step(self, batch, batch_idx):
        #load precalculated reconstructions for non-sparse sampling approach, reconstruct on the fly for sparse-sampling data
        if len (batch) == 3:
            noisy, pos, exptime = batch
        elif len(batch) == 4 and self.sparseSampling > 1:
            noisy, noisyPR, pos, exptime = batch
        else:
            noisy, reco, pos, exptime = batch

        # Move constants outside the loop
        n_angles = int(noisy.shape[1])
        angles = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]

        # Generate masks and subimages
        if self.subsampling == 'sinogram':
            noisy = noisy.swapaxes(1, 2)  # Inplace operation
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)
        del mask1, mask2
        
        if self.subsampling == 'sinogram':
            noisy_sub1 = noisy_sub1.swapaxes(1, 2)
            noisy_sub2 = noisy_sub2.swapaxes(1, 2)

        if self.dataFidelity == True and self.virtualSinogram == False:
            # save origSino for later
            middle_slice = self.n_slicesPR//(self.factor*2)
            noisy_measurement_target = noisy_sub1[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)

        n_angles = int(noisy_sub1.shape[1])
        angles_backproj = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]

        if self.doPhaseRetrieval:
            if self.subsampling == 'sinogram':
                pixel_size = (self.pixel_size*2, self.pixel_size)
            else:
                pixel_size = self.pixel_size
            # perform phase retrieval on subimages and keep only the central slice
            middle_slice = self.n_slicesPR//(self.factor*2)
            noisy_sub1 = compute_paganin_batch(noisy_sub1.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            noisy_sub2 = compute_paganin_batch(noisy_sub2.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            torch.cuda.empty_cache()

        # Concatenate and swap axes for sinogram stack
        proj_sub_stack = torch.concat((noisy_sub1, noisy_sub2), axis=0)
        del noisy_sub1, noisy_sub2
        torch.cuda.empty_cache()
        sin_stack_phase = proj_sub_stack.swapaxes(1, 2)
        del proj_sub_stack
        torch.cuda.empty_cache()

        reco_sub = self.reconstruct(sin_stack_phase, angles=angles_backproj) / 2 #check out if this factor makes sense for other subsampling methods
        del sin_stack_phase
        torch.cuda.empty_cache()
        
        reco_sub1, reco_sub2 = reco_sub[:self.n_slices], reco_sub[self.n_slices:]
        del reco_sub
        torch.cuda.empty_cache()
        
        # Compute noisy output and target
        noisy_inpt, pad = pad_to_divisible(reco_sub1, 32)
        del reco_sub1
        torch.cuda.empty_cache()
        noisy_inpt = self.normalize(noisy_inpt, pos, exptime)
        noisy_output = self(noisy_inpt)
        noisy_output = unpad_from_divisible(noisy_output, pad)
        del noisy_inpt, pad
        noisy_target = self.normalize(reco_sub2, pos, exptime)
        torch.cuda.empty_cache()

        lossN2N = self.loss(noisy_output, noisy_target)  
        torch.cuda.empty_cache()

        # Forward projection of denoised reconstruction
        forward_denoised = self.forward_proj(self.re_normalize(noisy_output, pos, exptime), angles=angles)

        #do forward phase prop 
        forward_denoised = padding(forward_denoised, npad_x=1000, npad_y=50)
        delta_map = forward_denoised * self.delta*10**-3
        beta_map = forward_denoised * self.beta*10**-3
        forward_denoised_pp = propTIE_torch(  
            delta=delta_map, 
            beta=beta_map, 
            energy=self.energy, 
            distance=self.distance, 
            px=pixel_size, 
            ind_terms=False, 
            supersample=1, 
            mode="TIE",
            use_float64 = False,
            batch_size = 225
            )
        del delta_map, beta_map
        torch.cuda.empty_cache()
        forward_denoised_pp = forward_denoised_pp[...,  50:-50, 1000:-1000]

        if self.virtualSinogram:
            forward_reco = self.forward_proj(reco_sub2, angles=angles)
            del reco_sub2
            torch.cuda.empty_cache()

            forward_reco = padding(forward_reco, npad_x=1000, npad_y=50)
            delta_map = forward_reco * self.delta*10**-3
            beta_map = forward_reco * self.beta*10**-3
            forward_reco_pp = propTIE_torch(  
                delta=delta_map, 
                beta=beta_map, 
                energy=self.energy, 
                distance=self.distance, 
                px=pixel_size, 
                ind_terms=False, 
                supersample=1, 
                mode="TIE",
                use_float64 = False,
                batch_size = 450
                )
            del delta_map, beta_map, forward_reco
            forward_reco_pp = forward_reco_pp[...,  50:-50, 1000:-1000]

            fidelity_loss = self.loss(forward_denoised_pp, forward_reco_pp)
            del forward_reco_pp
            torch.cuda.empty_cache()
        else:
            torch.cuda.empty_cache()
            fidelity_loss = self.loss(forward_denoised_pp, noisy_measurement_target)
            del noisy_measurement_target

        del forward_denoised_pp
        loss = self.LambdaN2N * lossN2N + self.LambdaFidelity * fidelity_loss

        # Log losses
        self.log('train_lossN2N', lossN2N, on_epoch=True, sync_dist=True)
        self.log('train_lossFidelity', fidelity_loss, on_epoch=True, sync_dist=True)
        del lossN2N, fidelity_loss, noisy_output, noisy_target
        torch.cuda.empty_cache()
        # Log final loss
        self.log('train_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
        return loss
  
    def validation_step(self, batch, batch_idx):
        #load precalculated reconstructions for non-sparse sampling approach, reconstruct on the fly for sparse-sampling data
        if len (batch) == 3:
            noisy, pos, exptime = batch
        elif len(batch) == 4 and self.sparseSampling > 1:
            noisy, noisyPR, pos, exptime = batch
        else:
            noisy, reco, pos, exptime = batch

        # Move constants outside the loop
        n_angles = int(noisy.shape[1])
        angles = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]

        # Generate masks and subimages
        if self.subsampling == 'sinogram':
            noisy = noisy.swapaxes(1, 2)  # Inplace operation
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)
        del mask1, mask2
        
        if self.subsampling == 'sinogram':
            noisy_sub1 = noisy_sub1.swapaxes(1, 2)
            noisy_sub2 = noisy_sub2.swapaxes(1, 2)

        if self.dataFidelity == True and self.virtualSinogram == False:
            # save origSino for later
            middle_slice = self.n_slicesPR//(self.factor*2)
            noisy_measurement_target = noisy_sub1[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)

        n_angles = int(noisy_sub1.shape[1])
        angles_backproj = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]

        if self.doPhaseRetrieval:
            if self.subsampling == 'sinogram':
                pixel_size = (self.pixel_size*2, self.pixel_size)
            else:
                pixel_size = self.pixel_size
            # perform phase retrieval on subimages and keep only the central slice
            middle_slice = self.n_slicesPR//(self.factor*2)
            noisy_sub1 = compute_paganin_batch(noisy_sub1.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            noisy_sub2 = compute_paganin_batch(noisy_sub2.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            torch.cuda.empty_cache()

        # Concatenate and swap axes for sinogram stack
        proj_sub_stack = torch.concat((noisy_sub1, noisy_sub2), axis=0)
        del noisy_sub1, noisy_sub2
        torch.cuda.empty_cache()
        sin_stack_phase = proj_sub_stack.swapaxes(1, 2)
        del proj_sub_stack
        torch.cuda.empty_cache()

        reco_sub = self.reconstruct(sin_stack_phase, angles=angles_backproj) / 2 #check out if this factor makes sense for other subsampling methods
        del sin_stack_phase
        torch.cuda.empty_cache()
        
        reco_sub1, reco_sub2 = reco_sub[:self.n_slices], reco_sub[self.n_slices:]
        del reco_sub
        torch.cuda.empty_cache()
        
        # Compute noisy output and target
        noisy_inpt, pad = pad_to_divisible(reco_sub1, 32)
        del reco_sub1
        torch.cuda.empty_cache()
        noisy_inpt = self.normalize(noisy_inpt, pos, exptime)
        noisy_output = self(noisy_inpt)
        noisy_output = unpad_from_divisible(noisy_output, pad)
        del noisy_inpt, pad
        noisy_target = self.normalize(reco_sub2, pos, exptime)
        torch.cuda.empty_cache()

        lossN2N = self.loss(noisy_output, noisy_target)  
        torch.cuda.empty_cache()

        # Forward projection of denoised reconstruction
        forward_denoised = self.forward_proj(self.re_normalize(noisy_output, pos, exptime), angles=angles)

        #do forward phase prop 
        forward_denoised = padding(forward_denoised, npad_x=1000, npad_y=50)
        delta_map = forward_denoised * self.delta*10**-3
        beta_map = forward_denoised * self.beta*10**-3
        forward_denoised_pp = propTIE_torch(  
            delta=delta_map, 
            beta=beta_map, 
            energy=self.energy, 
            distance=self.distance, 
            px=pixel_size, 
            ind_terms=False, 
            supersample=1, 
            mode="TIE",
            use_float64 = False,
            batch_size = 225
            )
        del delta_map, beta_map
        torch.cuda.empty_cache()
        forward_denoised_pp = forward_denoised_pp[...,  50:-50, 1000:-1000]

        if self.virtualSinogram:
            forward_reco = self.forward_proj(reco_sub2, angles=angles)
            del reco_sub2
            torch.cuda.empty_cache()

            forward_reco = padding(forward_reco, npad_x=1000, npad_y=50)
            delta_map = forward_reco * self.delta*10**-3
            beta_map = forward_reco * self.beta*10**-3
            forward_reco_pp = propTIE_torch(  
                delta=delta_map, 
                beta=beta_map, 
                energy=self.energy, 
                distance=self.distance, 
                px=pixel_size, 
                ind_terms=False, 
                supersample=1, 
                mode="TIE",
                use_float64 = False,
                batch_size = 450
                )
            del delta_map, beta_map, forward_reco
            forward_reco_pp = forward_reco_pp[...,  50:-50, 1000:-1000]

            fidelity_loss = self.loss(forward_denoised_pp, forward_reco_pp)
            del forward_reco_pp
            torch.cuda.empty_cache()
        else:
            torch.cuda.empty_cache()
            fidelity_loss = self.loss(forward_denoised_pp, noisy_measurement_target)
            del noisy_measurement_target

        del forward_denoised_pp
        loss = self.LambdaN2N * lossN2N + self.LambdaFidelity * fidelity_loss

        # Log losses
        self.log('val_lossN2N', lossN2N, on_epoch=True, sync_dist=True)
        self.log('val_lossFidelity', fidelity_loss, on_epoch=True, sync_dist=True)
        del lossN2N, fidelity_loss, noisy_output, noisy_target
        torch.cuda.empty_cache()
        # Log final loss
        self.log('val_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
        return loss
    
    @torch.no_grad()
    def get_train_images(self, batch, batch_idx):
        '''
        Function for debugging. Does the same things as the training_step function, but returns the images
        '''
        #load precalculated reconstructions for non-sparse sampling approach, reconstruct on the fly for sparse-sampling data
        if len (batch) == 3:
            noisy, pos, exptime = batch
            print('noisy shape:', noisy.shape, 'pos:', pos, 'exptime:', exptime)
        elif len(batch) == 4 and self.sparseSampling > 1:
            noisy, noisyPR, pos, exptime = batch
            print('noisy shape:', noisy.shape, 'noisyPR shape:', noisyPR.shape)
        else:
            noisy, reco, pos, exptime = batch
            print('noisy shape:', noisy.shape, 'reco shape:', reco.shape)

        # Move constants outside the loop
        n_angles = int(noisy.shape[1])
        angles = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]
        print(n_angles, angles.shape)

        # Generate masks and subimages
        if self.subsampling == 'sinogram':
            noisy = noisy.swapaxes(1, 2)  # Inplace operation
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)

        if self.subsampling == 'sinogram':
            noisy_sub1 = noisy_sub1.swapaxes(1, 2)
            noisy_sub2 = noisy_sub2.swapaxes(1, 2)

        print('noisy_sub1 shape:', noisy_sub1.shape, 'noisy_sub2 shape:', noisy_sub2.shape)

        if self.dataFidelity == True and self.virtualSinogram == False:
            # save origSino for later
            middle_slice = self.n_slicesPR//(self.factor*2)
            print(middle_slice)
            noisy_measurement_target = noisy_sub1[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)

        n_angles = int(noisy_sub1.shape[1])
        angles_backproj = torch.linspace(0, np.pi, n_angles + 1, device=noisy.device)[:-1]

        if self.doPhaseRetrieval:
            if self.subsampling == 'sinogram':
                pixel_size = (self.pixel_size*2, self.pixel_size)
            else:
                pixel_size = self.pixel_size
            # perform phase retrieval on subimages and keep only the central slice
            middle_slice = self.n_slicesPR//(self.factor*2)
            print(middle_slice)
            noisy_sub1 = compute_paganin_batch(noisy_sub1.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            noisy_sub2 = compute_paganin_batch(noisy_sub2.squeeze(), mu=self.mu, sigma=self.sigma, pixel_size=pixel_size, batch_size=self.batchsizePR)[:, :, middle_slice:middle_slice+1].swapaxes(0, 1)
            torch.cuda.empty_cache()

        print('noisy_sub1 pr shape:', noisy_sub1.shape, 'noisy_sub2 pr shape:', noisy_sub2.shape)

        # Concatenate and swap axes for sinogram stack
        proj_sub_stack = torch.concat((noisy_sub1, noisy_sub2), axis=0)
        torch.cuda.empty_cache()
        sin_stack_phase = proj_sub_stack.swapaxes(1, 2)
        torch.cuda.empty_cache()


        reco_sub = self.reconstruct(sin_stack_phase, angles=angles_backproj) / 2 #check out if this factor makes sense for other subsampling methods
        torch.cuda.empty_cache()
        
        reco_sub1, reco_sub2 = reco_sub[:self.n_slices], reco_sub[self.n_slices:]
        torch.cuda.empty_cache()
        print('reco_sub shape', reco_sub.shape, 'reco_sub1 shape:', reco_sub1.shape, 'reco_sub2 shape:', reco_sub2.shape)
        # Compute noisy output and target
        noisy_inpt, pad = pad_to_divisible(reco_sub1, 32)
        torch.cuda.empty_cache()
        noisy_inpt = self.normalize(noisy_inpt, pos, exptime)
        noisy_output = self(noisy_inpt)
        noisy_output = unpad_from_divisible(noisy_output, pad)
        noisy_target = self.normalize(reco_sub2, pos, exptime)
        torch.cuda.empty_cache()

        lossN2N = self.loss(noisy_output, noisy_target)  
        torch.cuda.empty_cache()

        # Forward projection of denoised reconstruction
        #forward_output = self.forward_proj(self.re_normalize(noisy_output, pos, exptime), angles=angles)
        forward_denoised = self.forward_proj(self.re_normalize(noisy_output, pos, exptime), angles=angles)
        print('forward_output shape:', forward_denoised.shape)

        #do forward phase prop 
        #DoTo check out if 1D prop works, fix code
        forward_denoised = padding(forward_denoised, npad_x=1000, npad_y=50)
        print(forward_denoised.shape)
        delta_map = forward_denoised * self.delta*10**-3
        beta_map = forward_denoised * self.beta*10**-3
        forward_denoised_pp = propTIE_torch(  
            delta=delta_map, 
            beta=beta_map, 
            energy=self.energy, 
            distance=self.distance, 
            px=pixel_size, 
            ind_terms=False, 
            supersample=1, 
            mode="TIE",
            use_float64 = False,
            batch_size = 225
            )
        del delta_map, beta_map
        torch.cuda.empty_cache()
        print('forward denoised pp shape', forward_denoised_pp.shape)
        forward_denoised_pp = forward_denoised_pp[...,  50:-50, 1000:-1000]
        print('forward denoised pp shape after removing pad', forward_denoised_pp.shape)

        if self.virtualSinogram:
            print('calculating fidelity loss with virtual')
            forward_reco = self.forward_proj(reco_sub2, angles=angles)
            torch.cuda.empty_cache()
        
        #forward_reco = forward_reco.swapaxes(0, 1)
        #forward_denoised = forward_denoised.swapaxes(0, 1)

            print('forward reco, forward output shape', forward_reco.shape, forward_denoised.shape)

            forward_reco = padding(forward_reco, npad_x=1000, npad_y=50)
            print(forward_reco.shape)
            delta_map = forward_reco * self.delta*10**-3
            beta_map = forward_reco * self.beta*10**-3
            forward_reco_pp = propTIE_torch(  
                delta=delta_map, 
                beta=beta_map, 
                energy=self.energy, 
                distance=self.distance, 
                px=pixel_size, 
                ind_terms=False, 
                supersample=1, 
                mode="TIE",
                use_float64 = False,
                batch_size = 450
                )
            forward_reco_pp = forward_reco_pp[...,  50:-50, 1000:-1000]

            fidelity_loss = self.loss(forward_denoised_pp, forward_reco_pp)
            torch.cuda.empty_cache()
        else:
            torch.cuda.empty_cache()
            print("torch.cuda.memory_allocated: %fGB"%(torch.cuda.memory_allocated(0)/1024/1024/1024))
            print("torch.cuda.memory_reserved: %fGB"%(torch.cuda.memory_reserved(0)/1024/1024/1024))
            print("torch.cuda.max_memory_reserved: %fGB"%(torch.cuda.max_memory_reserved(0)/1024/1024/1024))

            print('data fidelity with raw measured data')
            print('forward_denoised shape', forward_denoised_pp.shape)
            print('noisy_measurement_target shape', noisy_measurement_target.shape)
            fidelity_loss = self.loss(forward_denoised_pp, noisy_measurement_target)

        loss = self.LambdaN2N * lossN2N + self.LambdaFidelity * fidelity_loss

        # Log losses
        self.log('val_lossN2N', lossN2N, on_epoch=True, sync_dist=True)
        self.log('val_lossFidelity', fidelity_loss, on_epoch=True, sync_dist=True)
        torch.cuda.empty_cache()
        if self.virtualSinogram:
            if self.sparseSampling > 1:
                return noisy, noisyPR, noisy_sub1, noisy_sub2, reco_sub1, reco_sub2, noisy_inpt, noisy_output, noisy_target, forward_denoised, forward_reco, forward_denoised_pp, forward_reco_pp, lossN2N, fidelity_loss, loss
            else:
                return noisy, noisy_sub1, noisy_sub2, reco_sub1, reco_sub2, noisy_inpt, noisy_output, noisy_target, forward_denoised, forward_denoised_pp, forward_reco, forward_reco_pp, lossN2N, fidelity_loss, loss
        else:
            if self.sparseSampling > 1:
                return noisy, noisyPR, noisy_sub1, noisy_sub2, reco_sub1, reco_sub2, noisy_inpt, noisy_output, noisy_target, forward_denoised, forward_denoised_pp, noisy_measurement_target, lossN2N, fidelity_loss, loss
            else:
                return noisy, noisy_sub1, noisy_sub2, reco_sub1, reco_sub2, noisy_inpt, noisy_output, noisy_target, forward_denoised, forward_denoised_pp, noisy_measurement_target, lossN2N, fidelity_loss, loss   
        # Log final loss
        self.log('val_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)

    def configure_optimizers(self):
        if self.optimizer_algo == "Adam":
            optimizer = torch.optim.Adam(self.network.parameters(), lr=self.lr, **self.optimizer_params)
        if self.optimizer_algo == "AdamW":
            optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, **self.optimizer_params)
        print('optimizer', optimizer)
        if self.scheduler_algo == "CosineAnnealingWarmRestarts":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "StepLR":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "MultiStepLR":
             scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=[
                    int(20 * self.n_epoch/100) - 1,
                    int(40 * self.n_epoch/100) - 1,
                    int(60 * self.n_epoch/100) - 1,
                    int(80 * self.n_epoch/100) - 1
                ],
                 **self.scheduler_params
            )
            
        return {
           'optimizer': optimizer,
           'lr_scheduler': scheduler, 
           'monitor': 'val_loss'}

    def reconstruct(self, sin_stack_phase, crop=True, angles=None, filter="ram-lak"):
            """
            Reconstructs input sinogram stack using Filtered Back Projection (FBP).
            
            This function performs FBP reconstruction on a stack of sinograms. It applies
            padding to handle edge effects and uses the Ram-Lak filter for reconstruction.
            
            Args:
                sin_stack_phase (torch.Tensor): Stack of phase-retrieved sinograms [num_slices, n_angles, det_count]
                crop (bool): Whether to crop the reconstructed image to original size. Defaults to True.
                angles (torch.Tensor): Angular positions in radians. Must match n_angles dimension of input.
                
            Returns:
                torch.Tensor: Stack of reconstructed slices [num_slices, height, width]
            
            Notes:
                - Uses the Ram-Lak filter for FBP reconstruction
                - Applies padding with cosine fade to reduce edge artifacts
                - Final image is cropped to match input dimensions if crop=True
            """
            # Store original size for final cropping
            #print('move tensor to device')
            final_size = sin_stack_phase.shape[-1]
            #print('sin stack phase shape', sin_stack_phase.shape)
            # Apply padding to handle edge effects
            npad = final_size // 2
            det_count = final_size + 2*npad
            image_size = det_count
            padded_sinogram = padding_width_only(sin_stack_phase, npad)
            
            # Create Radon transform operator
            radon = Radon(
                image_size, 
                angles, 
                det_spacing=1,  # Detector pixel spacing
                clip_to_circle=True,  # Restrict reconstruction to circular field of view
                det_count=det_count
            )
            
            # Apply Ram-Lak filter to padded sinogram
            filtered_sinogram = radon.filter_sinogram(padded_sinogram, filter_name=filter)
            
            # Apply backprojection step of FBP
            fbp_filtered = radon.backprojection(filtered_sinogram)

            if crop:
                fbp_filtered = crop_and_mask(fbp_filtered, crop_size=(final_size, final_size))

            return fbp_filtered

    def forward_proj(self, reco_stack, angles=None):
                """
                
                Forward Projects reconstruction into sinogram space.
                
                
                Args:
                    reco_stack_phase (torch.Tensor): Stack of reconstructions
                    angles (torch.Tensor): Angular positions in radians. 
                    
                Returns:
                    torch.Tensor: Stack of forward projected sinograms 
                
                """

                # Store original size for final cropping
                #print('move tensor to device')
 
                image_size = reco_stack.shape[-1]
                
                # Create Radon transform operator
                radon = Radon(
                    image_size, 
                    angles, 
                    det_spacing=1,  # Detector pixel spacing
                    clip_to_circle=True,  # Restrict reconstruction to circular field of view
                    det_count=image_size
                )
                
                # Apply Ram-Lak filter to padded sinogram
                sinogram = radon.forward(reco_stack)

                return sinogram.swapaxes(0, 2)

    def pad_to_divisible(self, image, divisor):
        """
        Pads a tensor so that its height and width (last two dimensions) are divisible by a specified number.

        Args:
            image (torch.Tensor): Input tensor of shape (..., H, W).
            divisor (int): The number to which height and width should be divisible.

        Returns:
            torch.Tensor: Padded tensor.
            tuple: A tuple containing the padding before and after for height and width.
        """
        height, width = image.shape[-2:]

        pad_height = (divisor - (height % divisor)) % divisor
        pad_width = (divisor - (width % divisor)) % divisor

        pad_before_height = pad_height // 2
        pad_after_height = pad_height - pad_before_height

        pad_before_width = pad_width // 2
        pad_after_width = pad_width - pad_before_width

        padding = (pad_before_width, pad_after_width, pad_before_height, pad_after_height)  # Left, Right, Top, Bottom
        padded_image = F.pad(image, padding, mode='reflect')

        return padded_image, (pad_before_height, pad_after_height, pad_before_width, pad_after_width)
    
    def unpad_from_divisible(self, padded_image, original_size):
        """
        Unpads a tensor to its original size after padding.

        Args:
            padded_image (torch.Tensor): Padded tensor of shape (..., H, W).
            original_size (tuple): A tuple containing the padding before and after for height and width.

        Returns:
            torch.Tensor: Unpadded tensor.
        """
        pad_before_height, pad_after_height, pad_before_width, pad_after_width = original_size
        unpadded_image = padded_image[..., pad_before_height:-pad_after_height, pad_before_width:-pad_after_width]
        return unpadded_image

    def normalize(self, inpt, pos, exptime):
        mean, std = self.df_stats[self.df_stats['filename'] == f'reco_{exptime[0]}_pos{pos[0]}'][['mean', 'std']].values[0]
        inpt = (inpt - float(mean)) / float(std)
        return inpt

    def re_normalize(self, inpt, pos, exptime):
        mean, std = self.df_stats[self.df_stats['filename'] == f'reco_{exptime[0]}_pos{pos[0]}'][['mean', 'std']].values[0]
        inpt = inpt*float(std) + float(mean)
        return inpt
    
    # def on_after_backward(self):
    #     for name, param in self.named_parameters():
    #         if param.grad is not None:
    #             print(f"{name}: {param.grad.norm()}")
    #         else:
    #             print(f"{name}: No gradient")

class Neighbor2InverseClinical(pl.LightningModule):
    """
    A PyTorch Lightning module for Neighbor2Inverse Clinical image denoising. 
    Differs from the other Neighbor2Inverse variants by not having the phase retrieval step.
    """
    def __init__(self, 
                 network, 
                 Lambda1, 
                 Lambda2, 
                 increase_ratio, 
                 n_epoch, 
                 lr, 
                 loss_type='mse', 
                 optimizer_algo='Adam', 
                 scheduler_algo='MultiStepLR', 
                 optimizer_params={}, 
                 scheduler_params={}, 
                 gamma=0.5,
                 regularizer=True,
                 subsampling = 'projection',
                 ):
        
        super().__init__()
        self.network = network
        self.Lambda1 = Lambda1
        self.Lambda2 = Lambda2
        self.increase_ratio = increase_ratio
        self.n_epoch = n_epoch
        self.lr = lr
        self.loss_type = loss_type
        self.optimizer_algo = optimizer_algo
        self.optimizer_params = optimizer_params
        self.scheduler_algo = scheduler_algo
        self.scheduler_params = scheduler_params
        self.gamma = gamma
        self.loss = torch.nn.MSELoss(reduction='mean')
        self.regularizer = regularizer
        self.subsampling = subsampling

        if self.subsampling == 'sinogram':
            self.factor = 1 
        else:
            self.factor = 2

    def forward(self, x):
        return self.network(x)

    def training_step(self, batch, batch_idx):
        '''
        Training step for Neighbor2Inverse Clinical model.
        '''
        noisy, pat_name, filename, slice_index = batch
        batch_size = noisy.shape[0]
        n_angles = int(noisy.shape[1])
        angles = torch.linspace(0, 2*np.pi, n_angles, device=noisy.device)

        # Generate masks and subimages
        if self.subsampling == 'sinogram':
            noisy = noisy.swapaxes(1, 2)
        
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)
        
        if self.subsampling == 'sinogram':
            noisy_sub1 = noisy_sub1.swapaxes(1, 2)
            noisy_sub2 = noisy_sub2.swapaxes(1, 2)

        # Reconstruct subsampled data
        n_angles_sub = int(noisy_sub1.shape[1])
        angles_backproj = torch.linspace(0, 2*np.pi, n_angles_sub, device=noisy.device)
        
        proj_sub_stack = torch.concat((noisy_sub1, noisy_sub2), axis=0)
        del noisy_sub1, noisy_sub2
        
        sin_stack_phase = proj_sub_stack.swapaxes(1, 2)
        del proj_sub_stack
        torch.cuda.empty_cache()
        
        reco_sub = self.reconstruct(sin_stack_phase, angles=angles_backproj, image_size=256, source_distance=2000 // self.factor) / 2
        del sin_stack_phase
        
        reco_sub1, reco_sub2 = reco_sub[:batch_size], reco_sub[batch_size:]
        del reco_sub
        torch.cuda.empty_cache()

        # Apply denoising network
        noisy_inpt = reco_sub1
        del reco_sub1
        noisy_output = self(noisy_inpt)
        del noisy_inpt
        noisy_target = reco_sub2
        del reco_sub2
        torch.cuda.empty_cache()

        if self.regularizer:
            # Compute regularization loss
            Lambda = self.current_epoch / self.n_epoch * self.increase_ratio
            
            with torch.no_grad():
                # Reconstruct full resolution
                sino = noisy.swapaxes(1, 2)
                sino_reshaped = sino.reshape(batch_size * 2, 1, sino.shape[2], sino.shape[3])
                del sino
                
                reco = self.reconstruct(sino_reshaped, angles=angles)
                del sino_reshaped
                
                reco_re = reco.reshape(batch_size, 2, reco.shape[2], reco.shape[3])
                del reco

                # Denoise full resolution reconstruction
                if self.subsampling == 'sinogram':
                    reco_denoised = self(reco_re)
                    del reco_re
                else:
                    reco1, reco2 = reco_re[:, :1], reco_re[:, 1:]
                    del reco_re
                    
                    reco_denoised1 = self(reco1)
                    del reco1
                    
                    reco_denoised2 = self(reco2)
                    del reco2
                    
                    reco_denoised = torch.concat((reco_denoised1, reco_denoised2), axis=0)
                    del reco_denoised1, reco_denoised2
                
                torch.cuda.empty_cache()

                # Forward project denoised reconstruction
                forward_denoised = self.forward_proj(reco_denoised, angles=angles, image_size=512)
                del reco_denoised
                forward_denoised = [forward_denoised[i::batch_size, 0] for i in range(batch_size)]
                forward_denoised = torch.stack(forward_denoised, dim=0)
                forward_denoised = forward_denoised.swapaxes(1, 2)
                torch.cuda.empty_cache()

            # Apply subsampling to forward projection
            if self.subsampling == 'sinogram':
                forward_denoised = forward_denoised.swapaxes(1, 2)
            
            forward_denoised_sub1 = generate_subimages(forward_denoised, mask1)
            forward_denoised_sub2 = generate_subimages(forward_denoised, mask2)
            del forward_denoised, mask1, mask2
            torch.cuda.empty_cache()

            if self.subsampling == 'sinogram':
                forward_denoised_sub1 = forward_denoised_sub1.swapaxes(1, 2)
                forward_denoised_sub2 = forward_denoised_sub2.swapaxes(1, 2)
            
            # Reconstruct subsampled forward projection
            proj_forward_sub_stack = torch.concat((forward_denoised_sub1, forward_denoised_sub2), axis=0)
            del forward_denoised_sub1, forward_denoised_sub2
            
            sin_stack_phase_reg = proj_forward_sub_stack.swapaxes(1, 2)
            del proj_forward_sub_stack
            torch.cuda.empty_cache()

            backward_denoised_sub = self.reconstruct(sin_stack_phase_reg, angles=angles_backproj, image_size=256, source_distance=2000 // self.factor) / self.factor
            del sin_stack_phase_reg
            
            backward_denoised_sub = [backward_denoised_sub[i::batch_size] for i in range(batch_size)]
            backward_denoised_sub = torch.stack(backward_denoised_sub, dim=0)
            backward_denoised_sub1 = backward_denoised_sub[:, :1]
            backward_denoised_sub2 = backward_denoised_sub[:, 1:]
            del backward_denoised_sub
            torch.cuda.empty_cache()

            # Compute losses
            diff = noisy_output - noisy_target
            exp_diff = backward_denoised_sub1 - backward_denoised_sub2
            del backward_denoised_sub1, backward_denoised_sub2
            
            loss1 = torch.mean(diff ** 2)
            loss2 = Lambda * torch.mean((diff - exp_diff) ** 2)
            del diff, exp_diff
            
            loss = self.Lambda1 * loss1 + self.Lambda2 * loss2
            torch.cuda.empty_cache()

            # Log losses
            self.log('train_loss1', loss1, on_epoch=True, sync_dist=True)
            self.log('train_loss2', loss2, on_epoch=True, sync_dist=True)
            self.log('train_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
    
        return loss


    def validation_step(self, batch, batch_idx):
        '''
        Validation step for Neighbor2Inverse Clinical model.
        '''
        noisy, pat_name, filename, slice_index = batch
        batch_size = noisy.shape[0]
        n_angles = int(noisy.shape[1])
        angles = torch.linspace(0, 2*np.pi, n_angles, device=noisy.device)

        # Generate masks and subimages
        if self.subsampling == 'sinogram':
            noisy = noisy.swapaxes(1, 2)
        
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)
        
        if self.subsampling == 'sinogram':
            noisy_sub1 = noisy_sub1.swapaxes(1, 2)
            noisy_sub2 = noisy_sub2.swapaxes(1, 2)

        # Reconstruct subsampled data
        n_angles_sub = int(noisy_sub1.shape[1])
        angles_backproj = torch.linspace(0, 2*np.pi, n_angles_sub, device=noisy.device)
        
        proj_sub_stack = torch.concat((noisy_sub1, noisy_sub2), axis=0)
        del noisy_sub1, noisy_sub2
        
        sin_stack_phase = proj_sub_stack.swapaxes(1, 2)
        del proj_sub_stack
        torch.cuda.empty_cache()
        
        reco_sub = self.reconstruct(sin_stack_phase, angles=angles_backproj, image_size=256, source_distance=2000 // self.factor) / 2
        del sin_stack_phase
        
        reco_sub1, reco_sub2 = reco_sub[:batch_size], reco_sub[batch_size:]
        del reco_sub
        torch.cuda.empty_cache()

        # Apply denoising network
        noisy_inpt = reco_sub1
        del reco_sub1
        noisy_output = self(noisy_inpt)
        del noisy_inpt
        noisy_target = reco_sub2
        del reco_sub2
        torch.cuda.empty_cache()

        if self.regularizer:
            # Compute regularization loss
            Lambda = 1
            
            with torch.no_grad():
                # Reconstruct full resolution
                sino = noisy.swapaxes(1, 2)
                sino_reshaped = sino.reshape(batch_size * 2, 1, sino.shape[2], sino.shape[3])
                del sino
                reco = self.reconstruct(sino_reshaped, angles=angles)
                del sino_reshaped
                
                reco_re = reco.reshape(batch_size, 2, reco.shape[2], reco.shape[3])
                del reco

                # Denoise full resolution reconstruction
                if self.subsampling == 'sinogram':
                    reco_denoised = self(reco_re)
                    del reco_re
                else:
                    reco1, reco2 = reco_re[:, :1], reco_re[:, 1:]
                    del reco_re
                    
                    reco_denoised1 = self(reco1)
                    del reco1
                    
                    reco_denoised2 = self(reco2)
                    del reco2
                    
                    reco_denoised = torch.concat((reco_denoised1, reco_denoised2), axis=0)
                    del reco_denoised1, reco_denoised2
                
                torch.cuda.empty_cache()

                # Forward project denoised reconstruction
                forward_denoised = self.forward_proj(reco_denoised, angles=angles, image_size=512)
                del reco_denoised
                forward_denoised = [forward_denoised[i::batch_size, 0] for i in range(batch_size)]
                forward_denoised = torch.stack(forward_denoised, dim=0)
                forward_denoised = forward_denoised.swapaxes(1, 2)
                torch.cuda.empty_cache()

            # Apply subsampling to forward projection
            if self.subsampling == 'sinogram':
                forward_denoised = forward_denoised.swapaxes(1, 2)
            
            forward_denoised_sub1 = generate_subimages(forward_denoised, mask1)
            forward_denoised_sub2 = generate_subimages(forward_denoised, mask2)
            del forward_denoised, mask1, mask2
            torch.cuda.empty_cache()

            if self.subsampling == 'sinogram':
                forward_denoised_sub1 = forward_denoised_sub1.swapaxes(1, 2)
                forward_denoised_sub2 = forward_denoised_sub2.swapaxes(1, 2)
            
            # Reconstruct subsampled forward projection
            proj_forward_sub_stack = torch.concat((forward_denoised_sub1, forward_denoised_sub2), axis=0)
            del forward_denoised_sub1, forward_denoised_sub2
            
            sin_stack_phase_reg = proj_forward_sub_stack.swapaxes(1, 2)
            del proj_forward_sub_stack
            torch.cuda.empty_cache()

            backward_denoised_sub = self.reconstruct(sin_stack_phase_reg, angles=angles_backproj, image_size=256, source_distance=2000 // self.factor) / self.factor
            del sin_stack_phase_reg
            
            backward_denoised_sub = [backward_denoised_sub[i::batch_size] for i in range(batch_size)]
            backward_denoised_sub = torch.stack(backward_denoised_sub, dim=0)
            backward_denoised_sub1 = backward_denoised_sub[:, :1]
            backward_denoised_sub2 = backward_denoised_sub[:, 1:]
            del backward_denoised_sub
            torch.cuda.empty_cache()

            # Compute losses
            diff = noisy_output - noisy_target
            exp_diff = backward_denoised_sub1 - backward_denoised_sub2
            del backward_denoised_sub1, backward_denoised_sub2
            
            loss1 = torch.mean(diff ** 2)
            loss2 = Lambda * torch.mean((diff - exp_diff) ** 2)
            del diff, exp_diff
            
            loss = self.Lambda1 * loss1 + self.Lambda2 * loss2
            torch.cuda.empty_cache()

            # Log losses
            self.log('val_loss1', loss1, on_epoch=True, sync_dist=True)
            self.log('val_loss2', loss2, on_epoch=True, sync_dist=True)
            self.log('val_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
            
        return loss
    
    def get_train_images(self, batch, batch_idx):
        '''
        Function for debugging. Does the same things as the training_step/validation_step function, but returns the images
        '''
        noisy, pat_name, filename, slice_index = batch
        batch_size = noisy.shape[0]
        n_angles = int(noisy.shape[1])
        angles = torch.linspace(0, 2*np.pi, n_angles, device=noisy.device)
        
        print(f"Input: n_angles={n_angles}, noisy shape={noisy.shape}")

        # Generate masks and subimages
        if self.subsampling == 'sinogram':
            noisy = noisy.swapaxes(1, 2)
        
        mask1, mask2 = generate_mask_pair(noisy)
        noisy_sub1 = generate_subimages(noisy, mask1)
        noisy_sub2 = generate_subimages(noisy, mask2)
        
        if self.subsampling == 'sinogram':
            noisy_sub1 = noisy_sub1.swapaxes(1, 2)
            noisy_sub2 = noisy_sub2.swapaxes(1, 2)
        
        print(f"Subsampled: noisy_sub1 shape={noisy_sub1.shape}, noisy_sub2 shape={noisy_sub2.shape}")

        # Reconstruct subsampled data
        n_angles_sub = int(noisy_sub1.shape[1])
        angles_backproj = torch.linspace(0, 2*np.pi, n_angles_sub, device=noisy.device)
        
        proj_sub_stack = torch.concat((noisy_sub1, noisy_sub2), axis=0)
        #del noisy_sub1, noisy_sub2
        
        sin_stack_phase = proj_sub_stack.swapaxes(1, 2)
        #del proj_sub_stack
        torch.cuda.empty_cache()
        
        print(f"Reconstructing subsampled sinogram: shape={sin_stack_phase.shape}")
        reco_sub = self.reconstruct(sin_stack_phase, angles=angles_backproj, image_size=256, source_distance=2000 // self.factor) / 2
        #del sin_stack_phase
        
        reco_sub1, reco_sub2 = reco_sub[:batch_size], reco_sub[batch_size:]
        #del reco_sub
        torch.cuda.empty_cache()
        
        print(f"Reconstructed: reco_sub1 shape={reco_sub1.shape}, reco_sub2 shape={reco_sub2.shape}")

        # Apply denoising network
        #del reco_sub1
        
        noisy_inpt = reco_sub1
        noisy_output = self(noisy_inpt)
        #del noisy_inpt
        noisy_target = reco_sub2
        #del reco_sub2
        torch.cuda.empty_cache()

        if self.regularizer:
            # Compute regularization loss
            Lambda = self.current_epoch / self.n_epoch * self.increase_ratio
            
            with torch.no_grad():
                # Reconstruct full resolution
                sino = noisy.swapaxes(1, 2)
                sino_reshaped = sino.reshape(batch_size * 2, 1, sino.shape[2], sino.shape[3])
                #del sino
                
                print(f"Full reconstruction: sino shape={sino_reshaped.shape}")
                reco = self.reconstruct(sino_reshaped, angles=angles)
                #del sino_reshaped
                
                reco_re = reco.reshape(batch_size, 2, reco.shape[2], reco.shape[3])
                print(f"Reshaped reconstruction: reco shape={reco.shape}")

                # Denoise full resolution reconstruction
                if self.subsampling == 'sinogram':
                    reco_denoised = self(reco_re)
                    #del reco
                else:
                    reco1, reco2 = reco_re[:, :1], reco_re[:, 1:]
                    #del reco
                    
                    reco_denoised1 = self(reco1)
                    #del reco1
                    
                    reco_denoised2 = self(reco2)
                    #del reco2
                    
                    reco_denoised = torch.concat((reco_denoised1, reco_denoised2), axis=0)
                    #del reco_denoised1, reco_denoised2
                
                torch.cuda.empty_cache()
                print(f"Denoised reconstruction: shape={reco_denoised.shape}")

                # Forward project denoised reconstruction
                forward_denoised = self.forward_proj(reco_denoised, angles=angles, image_size=512)
                #del reco_denoised
                print(f"Forward projection before reshape: shape={forward_denoised.shape}")
                forward_denoised = [forward_denoised[i::batch_size, 0] for i in range(batch_size)]
                forward_denoised = torch.stack(forward_denoised, dim=0)
                print("correct restacking", forward_denoised.shape)
                forward_denoised = forward_denoised.swapaxes(1, 2)
                torch.cuda.empty_cache()
                
                print(f"Forward projection: shape={forward_denoised.shape}")

            # Apply subsampling to forward projection
            if self.subsampling == 'sinogram':
                forward_denoised = forward_denoised.swapaxes(1, 2)
            
            print(f"Masks: mask1 shape={mask1.shape}, mask2 shape={mask2.shape}")
            
            forward_denoised_sub1 = generate_subimages(forward_denoised, mask1)
            forward_denoised_sub2 = generate_subimages(forward_denoised, mask2)
            #del forward_denoised, mask1, mask2
            torch.cuda.empty_cache()

            if self.subsampling == 'sinogram':
                forward_denoised_sub1 = forward_denoised_sub1.swapaxes(1, 2)
                forward_denoised_sub2 = forward_denoised_sub2.swapaxes(1, 2)
            
            # Reconstruct subsampled forward projection
            proj_forward_sub_stack = torch.concat((forward_denoised_sub1, forward_denoised_sub2), axis=0)
            print("shape of proj_forward_sub_stack:", proj_forward_sub_stack.shape)
            #del forward_denoised_sub1, forward_denoised_sub2
            
            sin_stack_phase_reg = proj_forward_sub_stack.swapaxes(1, 2)
            print(f"Sinogram for backward projection: shape={sin_stack_phase_reg.shape}")
            #sin_stack_phase_reg = sin_stack_phase_reg.reshape(batch_size * 2, 1, sin_stack_phase_reg.shape[2], sin_stack_phase_reg.shape[3])
            #del proj_forward_sub_stack
            torch.cuda.empty_cache()

            print(f"Backward reconstruction: sinogram shape={sin_stack_phase_reg.shape}")
            backward_denoised_sub = self.reconstruct(sin_stack_phase_reg, angles=angles_backproj, image_size=256, source_distance=2000 // self.factor) / self.factor
            #del sin_stack_phase_reg
            
            backward_denoised_sub = [backward_denoised_sub[i::batch_size] for i in range(batch_size)]
            backward_denoised_sub = torch.stack(backward_denoised_sub, dim=0)
            print("correct restacking backward:", backward_denoised_sub.shape)
            backward_denoised_sub1 = backward_denoised_sub[:, :1]
            backward_denoised_sub2 = backward_denoised_sub[:, 1:]
            #del backward_denoised_sub
            torch.cuda.empty_cache()
            
            print(f"Backward: sub1 shape={backward_denoised_sub1.shape}, sub2 shape={backward_denoised_sub2.shape}")

            # Compute losses
            diff = noisy_output - noisy_target
            exp_diff = backward_denoised_sub1 - backward_denoised_sub2
            
            loss1 = torch.mean(diff ** 2)
            loss2 = Lambda * torch.mean((diff - exp_diff) ** 2)
            #del diff, exp_diff
            
            loss = self.Lambda1 * loss1 + self.Lambda2 * loss2
            torch.cuda.empty_cache()

            # Log losses
            self.log('val_loss1', loss1, on_epoch=True, sync_dist=True)
            self.log('val_loss2', loss2, on_epoch=True, sync_dist=True)
            self.log('val_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
            
            return noisy, noisy_sub1, noisy_sub2, reco_sub1, reco_sub2, noisy_inpt, noisy_output, noisy_target, reco, reco_re, reco_denoised, forward_denoised, forward_denoised_sub1, forward_denoised_sub2, backward_denoised_sub1, backward_denoised_sub2, loss1, loss2, loss

        else:
            loss = self.loss(noisy_output, noisy_target)
            self.log('val_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
            
            return noisy, noisy_output, noisy_target, loss

    def configure_optimizers(self):
        if self.optimizer_algo == "Adam":
            optimizer = torch.optim.Adam(self.network.parameters(), lr=self.lr, **self.optimizer_params)
        if self.optimizer_algo == "AdamW":
            optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, **self.optimizer_params)
        print('optimizer', optimizer)
        if self.scheduler_algo == "CosineAnnealingWarmRestarts":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "StepLR":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "MultiStepLR":
             scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=[
                    int(20 * self.n_epoch/100) - 1,
                    int(40 * self.n_epoch/100) - 1,
                    int(60 * self.n_epoch/100) - 1,
                    int(80 * self.n_epoch/100) - 1
                ],
                 **self.scheduler_params
            )
            
        return {
           'optimizer': optimizer,
           'lr_scheduler': scheduler, 
           'monitor': 'val_loss'}

    def reconstruct(self, sinogram, angles=None, filter="ram-lak", image_size=512, source_distance=2000):
            """
            Reconstructs input sinogram stack using Filtered Back Projection (FBP).
            
            This function performs FBP reconstruction on a stack of sinograms. It applies
            padding to handle edge effects and uses the Ram-Lak filter for reconstruction.
            
            Args:
                sin_stack_phase (torch.Tensor): Stack of phase-retrieved sinograms [num_slices, n_angles, det_count]
                crop (bool): Whether to crop the reconstructed image to original size. Defaults to True.
                angles (torch.Tensor): Angular positions in radians. Must match n_angles dimension of input.
                
            Returns:
                torch.Tensor: Stack of reconstructed slices [num_slices, height, width]
            
            Notes:
                - Uses the Ram-Lak filter for FBP reconstruction
                - Applies padding with cosine fade to reduce edge artifacts
                - Final image is cropped to match input dimensions if crop=True
            """
            # Store original size for final cropping
            #print('move tensor to device')
            #print('sin stack phase shape', sin_stack_phase.shape)
            # Apply padding to handle edge effects
            

            radon = RadonFanbeam(
                image_size, 
                angles, 
                source_distance=source_distance,
                det_spacing=1,  # Detector pixel spacing
                clip_to_circle=False,  # Restrict reconstruction to circular field of view
                det_count=int(2*image_size)
            )
            
            # Apply Ram-Lak filter to padded sinogram
            if filter == None:
                filtered_sinogram = sinogram
            else:
                filtered_sinogram = radon.filter_sinogram(sinogram, filter_name=filter)
            
            # Apply backprojection step of FBP
            fbp_filtered = radon.backprojection(filtered_sinogram)

            return fbp_filtered

    def forward_proj(self, reco_stack, angles=None, image_size=512):
        """

        Forward Projects reconstruction into sinogram space.


        Args:
            reco_stack_phase (torch.Tensor): Stack of reconstructions
            angles (torch.Tensor): Angular positions in radians. 
            
        Returns:
            torch.Tensor: Stack of forward projected sinograms 

        """


        radon = RadonFanbeam(
            image_size, 
            angles, 
            source_distance=2000,
            det_spacing=1,  # Detector pixel spacing
            clip_to_circle=False,  # Restrict reconstruction to circular field of view
            det_count=int(2*image_size)
        )
        #print("reco_stack shape:", reco_stack.shape)
        sinogram = radon.forward(reco_stack.float())
        #print("forward proj sinogram shape:", sinogram.shape)
        return sinogram
    

    def pad_to_divisible(self, image, divisor):
        """
        Pads a tensor so that its height and width (last two dimensions) are divisible by a specified number.

        Args:
            image (torch.Tensor): Input tensor of shape (..., H, W).
            divisor (int): The number to which height and width should be divisible.

        Returns:
            torch.Tensor: Padded tensor.
            tuple: A tuple containing the padding before and after for height and width.
        """
        height, width = image.shape[-2:]

        pad_height = (divisor - (height % divisor)) % divisor
        pad_width = (divisor - (width % divisor)) % divisor

        pad_before_height = pad_height // 2
        pad_after_height = pad_height - pad_before_height

        pad_before_width = pad_width // 2
        pad_after_width = pad_width - pad_before_width

        padding = (pad_before_width, pad_after_width, pad_before_height, pad_after_height)  # Left, Right, Top, Bottom
        padded_image = F.pad(image, padding, mode='reflect')

        return padded_image, (pad_before_height, pad_after_height, pad_before_width, pad_after_width)
    
    def unpad_from_divisible(self, padded_image, original_size):
        """
        Unpads a tensor to its original size after padding.

        Args:
            padded_image (torch.Tensor): Padded tensor of shape (..., H, W).
            original_size (tuple): A tuple containing the padding before and after for height and width.

        Returns:
            torch.Tensor: Unpadded tensor.
        """
        pad_before_height, pad_after_height, pad_before_width, pad_after_width = original_size
        unpadded_image = padded_image[..., pad_before_height:-pad_after_height, pad_before_width:-pad_after_width]
        return unpadded_image
    
    # Uncomment the following method to print gradient norms after each backward pass for debugging
    # def on_after_backward(self):
    #     for name, param in self.named_parameters():
    #         if param.grad is not None:
    #             print(f"{name}: {param.grad.norm()}")
    #         else:
    #             print(f"{name}: No gradient")

class LitmodelSupervised(pl.LightningModule):
    """
    A PyTorch Lightning module for supervised denoising. 
    Performs the reconstruction on the fly from clean & noisy sinograms.
    """
    def __init__(self, 
                 network, 
                 lr, 
                 loss_type='mse', 
                 optimizer_algo='Adam', 
                 scheduler_algo='MultiStepLR', 
                 optimizer_params={}, 
                 scheduler_params={}, 
                 gamma=0.5,
                 ):
        
        super().__init__()
        self.network = network
        self.lr = lr
        self.loss_type = loss_type
        self.optimizer_algo = optimizer_algo
        self.optimizer_params = optimizer_params
        self.scheduler_algo = scheduler_algo
        self.scheduler_params = scheduler_params
        self.gamma = gamma
        self.loss = torch.nn.MSELoss(reduction='mean')

    def forward(self, x):
        return self.network(x)

    def training_step(self, batch, batch_idx):
        '''
        Function for debugging. Does the same things as the training_step/validation_step function, but returns the images
        '''
        proj_clean, proj_noisy, pat_name, filename, slice_index = batch
        batch_size = proj_noisy.shape[0]
        n_angles = int(proj_noisy.shape[1])
        angles = torch.linspace(0, 2*np.pi, n_angles, device=proj_noisy.device)
        
        proj_stack = torch.concat((proj_clean, proj_noisy), axis=0)
        
        sin_stack = proj_stack.swapaxes(1, 2)
        torch.cuda.empty_cache()
        
        reco = self.reconstruct(sin_stack, angles=angles, image_size=512, source_distance=2000)
        
        reco_clean, reco_noisy = reco[:batch_size], reco[batch_size:]
        torch.cuda.empty_cache()
        

        output = self(reco_noisy)
        loss = self.loss(output, reco_clean)
        self.log('train_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
            
        return loss

    def validation_step(self, batch, batch_idx):
        '''
        Function for debugging. Does the same things as the training_step/validation_step function, but returns the images
        '''
        proj_clean, proj_noisy, pat_name, filename, slice_index = batch
        batch_size = proj_noisy.shape[0]
        n_angles = int(proj_noisy.shape[1])
        angles = torch.linspace(0, 2*np.pi, n_angles, device=proj_noisy.device)
        
        proj_stack = torch.concat((proj_clean, proj_noisy), axis=0)
        
        sin_stack = proj_stack.swapaxes(1, 2)
        torch.cuda.empty_cache()
        
        reco = self.reconstruct(sin_stack, angles=angles, image_size=512, source_distance=2000)
        
        reco_clean, reco_noisy = reco[:batch_size], reco[batch_size:]
        torch.cuda.empty_cache()
        

        output = self(reco_noisy)
        loss = self.loss(output, reco_clean)
        self.log('val_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
            
        return loss
    
    def get_train_images(self, batch, batch_idx):
        '''
        Function for debugging. Does the same things as the training_step/validation_step function, but returns the images
        '''
        proj_clean, proj_noisy, pat_name, filename, slice_index = batch
        batch_size = proj_noisy.shape[0]
        n_angles = int(proj_noisy.shape[1])
        angles = torch.linspace(0, 2*np.pi, n_angles, device=proj_noisy.device)
        
        proj_stack = torch.concat((proj_clean, proj_noisy), axis=0)
        print("proj_stack", proj_stack.shape)
        #del noisy_sub1, noisy_sub2
        
        sin_stack = proj_stack.swapaxes(1, 2)
        print("sin_stack", sin_stack.shape)
        #del proj_sub_stack
        torch.cuda.empty_cache()
        
        print(f"Reconstructing sinogram: shape={sin_stack.shape}")
        reco = self.reconstruct(sin_stack, angles=angles, image_size=512, source_distance=2000)
        
        reco_clean, reco_noisy = reco[:batch_size], reco[batch_size:]
        #del reco_sub
        torch.cuda.empty_cache()
        
        print(f"Reconstructed: reco_clean shape={reco_clean.shape}, reco_noisy shape={reco_noisy.shape}")
        # Apply denoising network
        #del reco_sub1
        output = self(reco_noisy)
        loss = self.loss(output, reco_clean)
            #self.log('train_loss', loss, on_epoch=True, sync_dist=True, prog_bar=True)
            
        return proj_clean, proj_noisy, proj_stack, output, reco, reco_clean, reco_noisy, loss

    def configure_optimizers(self):
        if self.optimizer_algo == "Adam":
            optimizer = torch.optim.Adam(self.network.parameters(), lr=self.lr, **self.optimizer_params)
        if self.optimizer_algo == "AdamW":
            optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, **self.optimizer_params)
        print('optimizer', optimizer)
        if self.scheduler_algo == "CosineAnnealingWarmRestarts":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "StepLR":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **self.scheduler_params)
        if self.scheduler_algo == "MultiStepLR":
             scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=[
                    int(20 * self.n_epoch/100) - 1,
                    int(40 * self.n_epoch/100) - 1,
                    int(60 * self.n_epoch/100) - 1,
                    int(80 * self.n_epoch/100) - 1
                ],
                 **self.scheduler_params
            )
            
        return {
           'optimizer': optimizer,
           'lr_scheduler': scheduler, 
           'monitor': 'val_loss'}

    def reconstruct(self, sinogram, angles=None, filter="ram-lak", image_size=512, source_distance=2000):
            """
            Reconstructs input sinogram stack using Filtered Back Projection (FBP).
            
            This function performs FBP reconstruction on a stack of sinograms. It applies
            padding to handle edge effects and uses the Ram-Lak filter for reconstruction.
            
            Args:
                sin_stack_phase (torch.Tensor): Stack of phase-retrieved sinograms [num_slices, n_angles, det_count]
                crop (bool): Whether to crop the reconstructed image to original size. Defaults to True.
                angles (torch.Tensor): Angular positions in radians. Must match n_angles dimension of input.
                
            Returns:
                torch.Tensor: Stack of reconstructed slices [num_slices, height, width]
            
            Notes:
                - Uses the Ram-Lak filter for FBP reconstruction
                - Applies padding with cosine fade to reduce edge artifacts
                - Final image is cropped to match input dimensions if crop=True
            """
            # Store original size for final cropping
            #print('move tensor to device')
            #print('sin stack phase shape', sin_stack_phase.shape)
            # Apply padding to handle edge effects
            

            radon = RadonFanbeam(
                image_size, 
                angles, 
                source_distance=source_distance,
                det_spacing=1,  # Detector pixel spacing
                clip_to_circle=False,  # Restrict reconstruction to circular field of view
                det_count=int(2*image_size)
            )
            
            # Apply Ram-Lak filter to padded sinogram
            if filter == None:
                filtered_sinogram = sinogram
            else:
                filtered_sinogram = radon.filter_sinogram(sinogram, filter_name=filter)
            
            # Apply backprojection step of FBP
            fbp_filtered = radon.backprojection(filtered_sinogram)

            return fbp_filtered

    def forward_proj(self, reco_stack, angles=None, image_size=512):
        """

        Forward Projects reconstruction into sinogram space.


        Args:
            reco_stack_phase (torch.Tensor): Stack of reconstructions
            angles (torch.Tensor): Angular positions in radians. 
            
        Returns:
            torch.Tensor: Stack of forward projected sinograms 

        """


        radon = RadonFanbeam(
            image_size, 
            angles, 
            source_distance=2000,
            det_spacing=1,  # Detector pixel spacing
            clip_to_circle=False,  # Restrict reconstruction to circular field of view
            det_count=int(2*image_size)
        )
        #print("reco_stack shape:", reco_stack.shape)
        sinogram = radon.forward(reco_stack.float())
        #print("forward proj sinogram shape:", sinogram.shape)
        return sinogram
    

    def pad_to_divisible(self, image, divisor):
        """
        Pads a tensor so that its height and width (last two dimensions) are divisible by a specified number.

        Args:
            image (torch.Tensor): Input tensor of shape (..., H, W).
            divisor (int): The number to which height and width should be divisible.

        Returns:
            torch.Tensor: Padded tensor.
            tuple: A tuple containing the padding before and after for height and width.
        """
        height, width = image.shape[-2:]

        pad_height = (divisor - (height % divisor)) % divisor
        pad_width = (divisor - (width % divisor)) % divisor

        pad_before_height = pad_height // 2
        pad_after_height = pad_height - pad_before_height

        pad_before_width = pad_width // 2
        pad_after_width = pad_width - pad_before_width

        padding = (pad_before_width, pad_after_width, pad_before_height, pad_after_height)  # Left, Right, Top, Bottom
        padded_image = F.pad(image, padding, mode='reflect')

        return padded_image, (pad_before_height, pad_after_height, pad_before_width, pad_after_width)
    
    def unpad_from_divisible(self, padded_image, original_size):
        """
        Unpads a tensor to its original size after padding.

        Args:
            padded_image (torch.Tensor): Padded tensor of shape (..., H, W).
            original_size (tuple): A tuple containing the padding before and after for height and width.

        Returns:
            torch.Tensor: Unpadded tensor.
        """
        pad_before_height, pad_after_height, pad_before_width, pad_after_width = original_size
        unpadded_image = padded_image[..., pad_before_height:-pad_after_height, pad_before_width:-pad_after_width]
        return unpadded_image
    
    # Uncomment the following method to print gradient norms after each backward pass for debugging
    # def on_after_backward(self):
    #     for name, param in self.named_parameters():
    #         if param.grad is not None:
    #             print(f"{name}: {param.grad.norm()}")
    #         else:
    #             print(f"{name}: No gradient")


def padding_width_only(tensor: torch.Tensor, npad: int) -> torch.Tensor:
    """
    Pad torch tensor only in the width dimension (last dimension) with cosine fade.
    
    This function applies periodic padding with cosine fade to create a smooth transition
    at the edges of the image in the width dimension only. The height dimension remains
    unchanged.
    
    Args:
        tensor (torch.Tensor): Input tensor with shape [batch, height, width] or [batch, channels, height, width]
        npad (int): Number of padding pixels to add on each side of width dimension
        
    Returns:
        torch.Tensor: Padded tensor with smooth transitions at width boundaries
    """
    device = tensor.device
    # Create cosine fade weights for smooth transition
    weight_major = 0.5 + 0.5 * torch.cos(
        torch.linspace(0., torch.pi * 0.5, npad)).to(device)
    weight_minor = 0.5 + 0.5 * torch.cos(
        torch.linspace(torch.pi, torch.pi * 0.5, npad)).to(device)
    
    # Determine input tensor dimensions
    if len(tensor.shape) == 3:  # [batch, height, width]
        # Apply padding only in the width dimension (dim=2)
        ten_pad = torch.nn.functional.pad(tensor, (npad, npad, 0, 0))
        
        # Create smooth transitions at left border
        ten_pad[..., :npad] = \
            torch.flip(weight_major, (0,))[None, None, :] \
            * ten_pad[..., npad][..., None] \
            + torch.flip(weight_minor, (0,))[None, None, :] \
            * ten_pad[..., -npad][..., None]
        
        # Create smooth transitions at right border
        ten_pad[..., -npad:] = \
            weight_major[None, None, :] \
            * ten_pad[..., -npad-1][..., None] \
            + weight_minor[None, None, :] \
            * ten_pad[..., npad][..., None]
            
    elif len(tensor.shape) == 4:  # [batch, channels, height, width]
        # Apply padding only in the width dimension (dim=3)
        ten_pad = torch.nn.functional.pad(tensor, (npad, npad, 0, 0))
        
        # Create smooth transitions at left border
        ten_pad[..., :npad] = \
            torch.flip(weight_major, (0,))[None, None, None, :] \
            * ten_pad[..., npad][..., None] \
            + torch.flip(weight_minor, (0,))[None, None, None, :] \
            * ten_pad[..., -npad][..., None]
        
        # Create smooth transitions at right border
        ten_pad[..., -npad:] = \
            weight_major[None, None, None, :] \
            * ten_pad[..., -npad-1][..., None] \
            + weight_minor[None, None, None, :] \
            * ten_pad[..., npad][..., None]
    else:
        raise ValueError(f"Unexpected tensor shape: {tensor.shape}. Expected 3D or 4D tensor.")
        
    return ten_pad


def crop_and_mask(image: torch.Tensor, crop_size: tuple):
    """
    Crops a batched grayscale PyTorch image tensor to a specified size and applies a circular mask.

    :param image: Input image tensor of shape (B, C, H, W).
    :param crop_size: Tuple (crop_width, crop_height).
    :return: Cropped and masked image tensor of shape (B, C, crop_height, crop_width).
    """
    if len(image.shape) == 3:  # [batch, angles, det_count]
        image = image[:, None]
    B, C, H, W = image.shape  # Batch, Channel, Height, Width
    crop_w, crop_h = crop_size

    # Ensure crop size is valid
    crop_w = min(crop_w, W)
    crop_h = min(crop_h, H)

    if crop_w <= 0 or crop_h <= 0:
        raise ValueError(f"Invalid crop size: {crop_size} for image dimensions: {image.shape}")


    # Compute cropping start points (center crop)
    start_x = (W - crop_w) // 2
    start_y = (H - crop_h) // 2

    # Crop the image (batched indexing)
    cropped_image = image[:, :, start_y:start_y + crop_h, start_x:start_x + crop_w]  # (B, C, crop_h, crop_w)

    # Create a circular mask (only need to compute it once per crop size)
    device = image.device  # Ensure mask is on the same device
    y = torch.arange(crop_h, device=device)
    x = torch.arange(crop_w, device=device)
    y, x = torch.meshgrid(y, x, indexing="ij")

    center_y, center_x = crop_h // 2, crop_w // 2
    radius = min(center_y, center_x)  # Radius to fit within cropped area

    mask = ((x - center_x) ** 2 + (y - center_y) ** 2 <= radius ** 2)  # (crop_h, crop_w)

    # Expand mask to match batch and channel dimensions
    mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, crop_h, crop_w)
    mask = mask.expand(B, C, -1, -1)  # (B, C, crop_h, crop_w)

    # Apply the mask
    masked_image = cropped_image * mask  # Element-wise multiplication

    return masked_image  # (B, C, crop_h, crop_w)

def paganin_kernel(shape: tuple, sigma: float,
                   pixel_size: float | tuple = 0.172) -> torch.Tensor:
    """
    Compute kernel for Paganin's phase retrieval.

    Args:
        shape (tuple): Projection shape (..., height, width)
        sigma (float): delta / mu * z
        pixel_size (float or tuple, optional): Sampling period. If a single float is provided, it is used for both
                                               dimensions. If a tuple is provided, it should be (pixel_size_u, pixel_size_v).
                                               Defaults to 0.172.

    Returns:
        torch.Tensor: Kernel
    """
    if isinstance(pixel_size, tuple):
        pixel_size_u, pixel_size_v = pixel_size
    else:
        pixel_size_u = pixel_size_v = pixel_size

    u = torch.fft.fftfreq(shape[-1], d=pixel_size_u)
    v = torch.fft.fftfreq(shape[-2], d=pixel_size_v)
    vv, uu = torch.meshgrid(v, u, indexing='ij')
    return 1 / (sigma * 4 * torch.pi**2 * (uu**2 + vv**2) + 1)

def convolve(proj: torch.Tensor,
             kernel: torch.Tensor) -> torch.Tensor:
    """
    Compute convolution on batch.

    Args:
        proj (torch.Tensor): projections (..., height, width)
        kernel (torch.Tensor): 2d kernel for convolution

    Returns:
        torch.Tensor: convolved tensor
    """
    device = proj.device
    kernel = kernel.to(device)
    return torch.fft.ifft2(torch.einsum(
        "hijk, jk -> hijk", torch.fft.fft2(proj), kernel)).real

def compute_phase_retrieval(proj: torch.Tensor, sigma: float,
                            pixel_size: float=0.009) -> torch.Tensor:
    """
    Compute Paganin phase retrieval.

    Args:
        proj (torch.Tensor): projections (..., w, h)
        sigma (float): simplified delta / mu * propagation_distance 
        pixel_size (float): pixel size. Defaults to 0.009.

    Returns:
        torch.Tensor: phase retrieved transmission images.
    """
    kernel = paganin_kernel(proj.shape, sigma, pixel_size)
    return convolve(proj, kernel)

def padding(tensor: torch.Tensor, npad_x: int, npad_y: int) -> torch.Tensor:
    """
    Pad torch tensor to be periodic with cosine fade, allowing individual padding for x and y directions.

    Args:
        tensor (torch.Tensor): Input tensor.
        npad_x (int): Padding size for the x (width) dimension.
        npad_y (int): Padding size for the y (height) dimension.

    Returns:
        torch.Tensor: Padded tensor.
    """
    device = tensor.device

    # Create cosine fade weights for x and y directions
    weight_major_x = 0.5 + 0.5 * torch.cos(torch.linspace(0., torch.pi * 0.5, npad_x)).to(device)
    weight_minor_x = 0.5 + 0.5 * torch.cos(torch.linspace(torch.pi, torch.pi * 0.5, npad_x)).to(device)
    weight_major_y = 0.5 + 0.5 * torch.cos(torch.linspace(0., torch.pi * 0.5, npad_y)).to(device)
    weight_minor_y = 0.5 + 0.5 * torch.cos(torch.linspace(torch.pi, torch.pi * 0.5, npad_y)).to(device)

    # Apply padding in both x and y directions
    ten_pad = torch.nn.functional.pad(tensor, (npad_x, npad_x, npad_y, npad_y))

    # Smooth transitions for y (height) dimension
    if len(tensor.shape) == 4:
        ten_pad[..., :npad_y, :] = (
            torch.flip(weight_major_y, (0,))[None, None, :, None] * ten_pad[..., npad_y, :][..., None, :]
            + torch.flip(weight_minor_y, (0,))[None, None, :, None] * ten_pad[..., -npad_y - 1, :][..., None, :]
        )
        ten_pad[..., -npad_y:, :] = (
            weight_major_y[None, None, :, None] * ten_pad[..., -npad_y - 1, :][..., None, :]
            + weight_minor_y[None, None, :, None] * ten_pad[..., npad_y, :][..., None, :]
        )

        # Smooth transitions for x (width) dimension
        ten_pad[..., :, :npad_x] = (
            torch.flip(weight_major_x, (0,))[None, None, None, :] * ten_pad[..., :, npad_x][..., :, None]
            + torch.flip(weight_minor_x, (0,))[None, None, None, :] * ten_pad[..., :, -npad_x - 1][..., :, None]
        )
        ten_pad[..., :, -npad_x:] = (
            weight_major_x[None, None, None, :] * ten_pad[..., :, -npad_x - 1][..., :, None]
            + weight_minor_x[None, None, None, :] * ten_pad[..., :, npad_x][..., :, None]
        )
    else:
        ten_pad[..., :npad_y, :] = (
            torch.flip(weight_major_y, (0,))[None, :, None] * ten_pad[..., npad_y, :][..., None, :]
            + torch.flip(weight_minor_y, (0,))[None, :, None] * ten_pad[..., -npad_y - 1, :][..., None, :]
        )
        ten_pad[..., -npad_y:, :] = (
            weight_major_y[None, :, None] * ten_pad[..., -npad_y - 1, :][..., None, :]
            + weight_minor_y[None, :, None] * ten_pad[..., npad_y, :][..., None, :]
        )

        # Smooth transitions for x (width) dimension
        ten_pad[..., :, :npad_x] = (
            torch.flip(weight_major_x, (0,))[None, None, :] * ten_pad[..., :, npad_x][..., :, None]
            + torch.flip(weight_minor_x, (0,))[None, None, :] * ten_pad[..., :, -npad_x - 1][..., :, None]
        )
        ten_pad[..., :, -npad_x:] = (
            weight_major_x[None, None, :] * ten_pad[..., :, -npad_x - 1][..., :, None]
            + weight_minor_x[None, None, :] * ten_pad[..., :, npad_x][..., :, None]
        )

    return ten_pad

def compute_paganin_batch(proj_stack,
                          mu, 
                          sigma,
                          pixel_size, 
                          batch_size):  
    
    pad_size_x = proj_stack.shape[-1] // 2
    pad_size_y = proj_stack.shape[-2] // 2

    phas_img_list = []
    # Calculate number of batches with ceiling division
    num_batches = (len(proj_stack) + batch_size - 1) // batch_size
    
    for k in range(num_batches):
        # Extract and prepare current batch
        start_idx = k * batch_size
        end_idx = min((k + 1) * batch_size, len(proj_stack))
        
        # Move batch to GPU, convert to float, and add small constant
        batch = proj_stack[start_idx:end_idx]

        if len(batch.shape) == 3:  # [batch, height, width]
                batch_pad = padding(batch, npad_x=pad_size_x, npad_y=pad_size_y)
        else:  # [batch, channels, height, width]
            batch_pad = padding(batch.view(batch.size(0), batch.size(2), batch.size(3)), npad_x=pad_size_x, npad_y=pad_size_y)
        #print(batch_pad.shape)
        # Add channel dimension if needed
        if len(batch_pad.shape) == 3:
            batch_pad = batch_pad[:, None]
            
        # Apply phase retrieval algorithm
        batch_paganin = compute_phase_retrieval(batch_pad, sigma=sigma, pixel_size=pixel_size)
        
        # Remove padding
        batch_paganin = batch_paganin[:, :, pad_size_y:-pad_size_y, pad_size_x:-pad_size_x]
        
        # Calculate absorption projection from phase-retrieved intensity
        batch_paganin_log = -1 / mu * torch.log(batch_paganin)

        phas_img_list.extend(batch_paganin_log)

    return torch.stack(phas_img_list, axis=0)


def pad_to_divisible(image, divisor):
    """
    Pads a tensor so that its height and width (last two dimensions) are divisible by a specified number.

    Args:
        image (torch.Tensor): Input tensor of shape (..., H, W).
        divisor (int): The number to which height and width should be divisible.

    Returns:
        torch.Tensor: Padded tensor.
        tuple: A tuple containing the padding before and after for height and width.
    """
    height, width = image.shape[-2:]

    pad_height = (divisor - (height % divisor)) % divisor
    pad_width = (divisor - (width % divisor)) % divisor

    pad_before_height = pad_height // 2
    pad_after_height = pad_height - pad_before_height

    pad_before_width = pad_width // 2
    pad_after_width = pad_width - pad_before_width

    padding = (pad_before_width, pad_after_width, pad_before_height, pad_after_height)  # Left, Right, Top, Bottom
    padded_image = F.pad(image, padding, mode='reflect')

    return padded_image, (pad_before_height, pad_after_height, pad_before_width, pad_after_width)

def unpad_from_divisible(padded_image, original_size):
    """
    Unpads a tensor to its original size after padding.

    Args:
        padded_image (torch.Tensor): Padded tensor of shape (..., H, W).
        original_size (tuple): A tuple containing the padding before and after for height and width.

    Returns:
        torch.Tensor: Unpadded tensor.
    """
    pad_before_height, pad_after_height, pad_before_width, pad_after_width = original_size
    
    # Handle height dimension
    if pad_after_height == 0:
        height_slice = slice(pad_before_height, None)
    else:
        height_slice = slice(pad_before_height, -pad_after_height)
    
    # Handle width dimension
    if pad_after_width == 0:
        width_slice = slice(pad_before_width, None)
    else:
        width_slice = slice(pad_before_width, -pad_after_width)
        
    unpadded_image = padded_image[..., height_slice, width_slice]
    return unpadded_image

def normalize(self, inpt, pos, exptime):
    mean, std = self.df_stats[self.df_stats['filename'] == f'reco_{exptime[0]}_pos{pos[0]}'][['mean', 'std']].values[0]
    inpt = (inpt - float(mean)) / float(std)
    return inpt

def re_normalize(self, inpt, pos, exptime):
    mean, std = self.df_stats[self.df_stats['filename'] == f'reco_{exptime[0]}_pos{pos[0]}'][['mean', 'std']].values[0]
    inpt = inpt*float(std) + float(mean)
    return inpt


def process_large_image(model, image, patch_size=512, divisor=32, overlap=0.1, batch_size=4):
    """
    Processes a large image in patches to fit the model's input size requirements,
    while ensuring divisibility by a divisor and minimizing edge artifacts with overlap.

    Args:
        image (torch.Tensor): Input image tensor of shape [1, C, H, W].
        model (torch.nn.Module): The CNN model to apply.
        patch_size (int): The size of the patches to divide the image into.
        divisor (int): The number to which height and width of patches should be divisible.
        overlap (float): The amount of overlap between patches (0.0 to 1.0).
        batch_size (int): The batch size to use when processing patches.

    Returns:
        torch.Tensor: The processed image tensor of the same shape as the input.
    """
    # 1. Calculate Patching Parameters
    batch_size_img, channels, height, width = image.shape
    stride = int(patch_size * (1 - overlap))

    # 2. Pad the Image to be Divisible by patch_size
    pad_height = (stride - (height % stride)) % stride
    pad_width = (stride - (width % stride)) % stride
    padded_image = torch.nn.functional.pad(image, (0, pad_width, 0, pad_height), mode='reflect')
    padded_height, padded_width = padded_image.shape[-2:]

    # 3. Generate Patches
    patches = padded_image.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
    patches = patches.view(-1, channels, patch_size, patch_size)

    # 4. Pad Patches to be Divisible by Divisor
    padded_patches = []
    original_sizes = []
    for patch in patches:
        padded_patch, original_size = pad_to_divisible(patch.unsqueeze(0), divisor)
        padded_patches.append(padded_patch)
        original_sizes.append(original_size)
    padded_patches = torch.cat(padded_patches, dim=0)

    # 5. Process Patches through the Model in Batches
    processed_patches = []

    for i in range(0, len(padded_patches), batch_size):
        batch_patches = padded_patches[i:i + batch_size]
        processed_batch = model(batch_patches)
        processed_patches.append(processed_batch)
    processed_patches = torch.cat(processed_patches, dim=0)

    # 6. Unpad Patches to Original Patch Size
    unpadded_patches = []
    for i, padded_patch in enumerate(processed_patches):
        unpadded_patch = unpad_from_divisible(padded_patch, original_sizes[i])
        unpadded_patches.append(unpadded_patch)
    unpadded_patches = torch.stack(unpadded_patches, dim=0)

    # 7. Reassemble the Image
    patches_height = (padded_height - patch_size) // stride + 1
    patches_width = (padded_width - patch_size) // stride + 1
    processed_image = torch.zeros_like(padded_image)
    weight_map = torch.zeros_like(padded_image)

    for i in range(patches_height):
        for j in range(patches_width):
            x_start = j * stride
            y_start = i * stride
            patch = unpadded_patches[i * patches_width + j].unsqueeze(0)
            processed_image[:, :, y_start:y_start + patch_size, x_start:x_start + patch_size] += patch
            weight_map[:, :, y_start:y_start + patch_size, x_start:x_start + patch_size] += 1.0  # Add a weight of 1 for each patch

    # 8. Average the Overlapping Regions
    processed_image /= weight_map

    # 9. Crop the Image to the Original Size
    final_image = processed_image[:, :, :height, :width]

    return final_image
