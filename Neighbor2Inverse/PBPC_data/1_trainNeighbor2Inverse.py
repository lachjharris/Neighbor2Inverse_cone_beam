import os
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
import sys
sys.path.append("../")
import lightning as pl
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from dataset import ProjDatasetSlice, ProjDataset, ConeBeamProjDataset
from modelLightning import *
import yaml
import sys
from copy import deepcopy
import argparse
from network import UNet
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from utils_callback import SavePredictionCallback, SavePredictionCallbackSlice, SavePredictionCallbackCone, SaveHyperparametersCallback

torch.set_float32_matmul_precision('medium')


def check_cone_config(trainparams):
    """
    The cone-beam path currently implements only projection subsampling
    with the Neighbor loss (L_Nei, MSE or L1), optionally with L_reg (regularizer: True).
    Fail loudly on anything else instead of silently ignoring it.
    """
    lp = trainparams['lightning_params']
    unsupported = []

    if lp.get('subsampling', 'projection') != 'projection':
        unsupported.append(f"subsampling='{lp['subsampling']}' (only 'projection')")
    if lp.get('dataFidelity', False):
        unsupported.append("dataFidelity=True")
    if lp.get('loss_type', 'mse') not in ('mse', 'l1'):
        unsupported.append(f"loss_type='{lp['loss_type']}' (only 'mse' or 'l1')")
    if trainparams.get('dataset', {}).get('sparseSampling', 1) != 1:
        unsupported.append("sparseSampling != 1")

    if unsupported:
        raise NotImplementedError(
            "Cone-beam training does not support: " + "; ".join(unsupported)
        )


def main(trainparams):
    # Optional top-level 'seed' in the YAML (default 42 = all earlier runs). It sets Lightning's
    # global seed (initial weights, data order, slice shuffling) AND offsets the counter that seeds
    # the training Neighbor masks (modelLightning.get_generator), which otherwise restarts at 0 in
    # every run. Seed 42 keeps offset 0, i.e. exactly the masks of all earlier runs. Validation
    # masks have their own fixed seed (val_mask_seed) and are unaffected.
    import modelLightning
    seed = int(trainparams.get('seed', 42))
    pl.seed_everything(seed)
    modelLightning.operation_seed_counter = 0 if seed == 42 else (seed + 1) * 1_000_000
    print(f"seed {seed}, Neighbor mask counter offset {modelLightning.operation_seed_counter}")
    is_cone = trainparams['lightning_params'].get('coneBeam', False)
    if is_cone:
        check_cone_config(trainparams)

    print("Let's go!", chr(sum(range(ord(min(str(not())))))))
    print(trainparams)
    
    # ----- initialize dataset -----
    if is_cone:

        dataset_train = ConeBeamProjDataset(
            **trainparams['dataset_train']
        )

        dataset_val = ConeBeamProjDataset(
            **trainparams['dataset_val']
        )

    elif trainparams['dataset']['path_reco']:

        dataset_train = ProjDatasetSlice(
            **trainparams['dataset'],
            **trainparams['dataset_train']
        )

        dataset_val = ProjDatasetSlice(
            **trainparams['dataset'],
            **trainparams['dataset_val']
        )

    else:

        dataset_train = ProjDataset(
            **trainparams['dataset'],
            **trainparams['dataset_train']
        )

        dataset_val = ProjDataset(
            **trainparams['dataset'],
            **trainparams['dataset_val']
        )

    # initialize the dataloaders
    dataloader_train = DataLoader(dataset_train, **trainparams['train_loader'])
    dataloader_val = DataLoader(dataset_val, **trainparams['val_loader'])

    base_network = UNet(**trainparams['base_network']['params'])
        
    # ----- init model -----
    if trainparams['lightning_params']['dataFidelity'] == False:
        litmodel = Neighbor2InverseSlice(network=base_network, 
                        **trainparams["lightning_params"],
                        optimizer_algo =  trainparams["optimizer_algo"],
                        scheduler_algo =  trainparams["scheduler_algo"],
                        optimizer_params = trainparams["optimizer_params"],
                        scheduler_params = trainparams["scheduler_params"],
                        n_slicesPR = trainparams.get("dataset", {}).get('n_slicesPR'),
                        )
        
    elif trainparams['lightning_params']['dataFidelity'] == True:
        litmodel = Neighbor2InverseDataFidelity(network=base_network, 
                        **trainparams["lightning_params"],
                        optimizer_algo =  trainparams["optimizer_algo"],
                        scheduler_algo =  trainparams["scheduler_algo"],
                        optimizer_params = trainparams["optimizer_params"],
                        scheduler_params = trainparams["scheduler_params"],
                        n_slicesPR = trainparams["dataset"]['n_slicesPR'],
                        )
    
    # -----  define callbacks/loggers -----
    if is_cone:
        save_path = os.path.abspath(trainparams['save_path'] + f"/{trainparams['name']}/")
    else:
        save_path = os.path.abspath(trainparams['save_path'] + f"/{trainparams['dataset']['exptime']}Sparse{int(trainparams['dataset']['sparseSampling'])}/{trainparams['name']}/")

    lr_monitor = pl.pytorch.callbacks.LearningRateMonitor(logging_interval='epoch') 
    tblogger = pl.pytorch.loggers.TensorBoardLogger(save_path) 
    csvlogger = pl.pytorch.loggers.CSVLogger(save_path, version=tblogger.version) 
    if is_cone and trainparams['lightning_params'].get('regularizer', True):
        # Cone + L_reg: val_loss is the total (L_Nei + L_reg); also show val_loss1 (= L_Nei),
        # e.g. "epoch=49-val_loss=0.04213-val_loss1=0.02120.ckpt".
        ckpt_filename = '{epoch}-{val_loss:.5f}-{val_loss1:.5f}'
    else:
        ckpt_filename = '{epoch}_valL{val_loss:.4f}'
    checkpoint = pl.pytorch.callbacks.ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=3, filename=ckpt_filename, save_last=True)

    # Optional top-level 'checkpoint_every_n_epochs: N' in the YAML: also keep every N-th epoch
    # regardless of val_loss (val L_Nei cannot see full-res denoising strength, so checkpoints are
    # selected afterwards on the validation mouse). Files are prefixed 'periodic_' and land in the
    # same checkpoints/ folder; N = 5 keeps epochs 4, 9, ..., 49. Absent or null: no change.
    checkpoint_every_n = trainparams.get('checkpoint_every_n_epochs')
    periodic_checkpoint = None
    if checkpoint_every_n:
        periodic_checkpoint = pl.pytorch.callbacks.ModelCheckpoint(
            monitor=None, save_top_k=-1, every_n_epochs=int(checkpoint_every_n),
            filename='periodic_' + ckpt_filename, save_last=False,
        )
        print(f"periodic checkpoints every {int(checkpoint_every_n)} epochs")

    if trainparams["earlyStopping"] == True:
        early_stopping = EarlyStopping(**trainparams["earlyStopping_params"]) #stops trainig process if performance does not improve anymore
    else:
        early_stopping = pl.pytorch.callbacks.EarlyStopping(monitor="val_loss", patience=10000) #dummy callback, will never trigger

    #init image logger
    if is_cone:
        prediction_callback = SavePredictionCallbackCone(
            output_dir=save_path + f"/lightning_logs/version_{tblogger.version}/predictions/",
            **trainparams['prediction_callback'],
        )
    elif trainparams['dataset']['path_reco'] is False:
        #load presaved test image
        
        prediction_callback = SavePredictionCallback(output_dir=save_path + f"/lightning_logs/version_{tblogger.version}/predictions/", 
                                                     imagepath_inpt=os.path.abspath("../../Test_Slices/") + f"/test_slice_{trainparams['dataset']['exptime']}_{int(1800/trainparams['dataset']['sparseSampling'])}projs.npy", 
                                                     imagepath_target=os.path.abspath("../../Test_Slices/") + f"/test_slice_{trainparams['dataset']['exptime']}_1800projs.npy", 
                                                     exptime=f"{trainparams['dataset']['exptime']}") 
    else:
        #use a slice from the validation set
        prediction_callback = SavePredictionCallbackSlice(dataset_val, output_dir=save_path + f"/lightning_logs/version_{tblogger.version}/predictions/") #saves an image of the current model prediction of the val set

    savetrainparams_callback  = SaveHyperparametersCallback(output_dir=save_path + f"/lightning_logs/version_{tblogger.version}/", file=trainparams) #saves a copy of the trainparams.yaml file in the same folder as the checkpoints
    
    # -----  init trainer and start training -----
    trainer = pl.Trainer(logger=[csvlogger, tblogger], 
                        callbacks=[cb for cb in [lr_monitor, checkpoint, periodic_checkpoint, savetrainparams_callback, prediction_callback, early_stopping] if cb is not None],
                        max_epochs=trainparams['lightning_params']['n_epoch'],
                        accelerator='gpu',
                        devices=trainparams['gpus'], 
                        **trainparams['trainer_params'],
                        #overfit_batches=1, #for debugging
                        )
    
    trainer.fit(litmodel, dataloader_train, dataloader_val)

if __name__ == '__main__':
    #option to provide some parameters via command line, overriding the values in the trainparams yaml file
    parser = argparse.ArgumentParser()
    # Add all your arguments...
    parser.add_argument("--trainparams", type=str, default="./trainparamsNeighbor2InverseProjSub.yml")
    parser.add_argument("--exptime", type=str, default=None)
    parser.add_argument("--sparseSampling", type=int, default=None)
    parser.add_argument("--gpu", type=int, default=None)
    args = parser.parse_args()
    with open(args.trainparams, 'r') as f:
        trainparams = yaml.safe_load(f)

    # Override parameters if provided
    if args.exptime is not None or args.sparseSampling is not None:
        trainparams.setdefault('dataset', {})
    if args.exptime is not None:
        trainparams['dataset']['exptime'] = args.exptime
    if args.sparseSampling is not None:
        trainparams['dataset']['sparseSampling'] = args.sparseSampling
    if args.gpu is not None:
        trainparams['gpus'] = [int(args.gpu)]
        print('trainparams gpu:', trainparams['gpus'])
        
    main(trainparams)