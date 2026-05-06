import os
import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger

from diffcsp.pl_modules.diffusion import CUSDiff
from diffcsp.data.cus_data import CUSDiffDataModule

@hydra.main(config_path="conf", config_name="default", version_base="1.2")
def main(cfg: DictConfig):
    
    print(OmegaConf.to_yaml(cfg))
    
    pl.seed_everything(cfg.seed)
    
    datamodule = CUSDiffDataModule(
        data_dir=cfg.data.data_dir,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers
    )
    
    model = CUSDiff(cfg)
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(cfg.train.ckpt_dir, "checkpoints"),
        filename="cus_diff_{epoch:03d}_{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        save_last=True,
    )
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    logger = TensorBoardLogger(save_dir=cfg.train.log_dir, name="cus_diff_logs")
    
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=cfg.train.epochs,
        callbacks=[checkpoint_callback, lr_monitor],
        logger=logger,
        gradient_clip_val=1.0, # 防止梯度爆炸
    )
    
    trainer.fit(model, datamodule=datamodule)
    
    trainer.test(model, datamodule=datamodule, ckpt_path="best")

if __name__ == "__main__":
    main()