from typing import Dict, Optional, Union, Sequence, Tuple

import torch
from pytorch_lightning import LightningModule
from torch import Tensor
from torch.nn import BCEWithLogitsLoss, MultiheadAttention
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR

from dataset.lavdf import Metadata
from loss import MaskedFrameLoss, MaskedContrastLoss, MaskedBsnppLoss,MaskedContrastLoss_czx
from .audio_encoder import get_audio_encoder
from .boundary_module_plus import BoundaryModulePlus, NestedUNet
from .frame_classifier import FrameLogisticRegression
from .fusion_module import ModalFeatureAttnBoundaryMapFusion, ModalFeatureAttnCfgFusion
from .video_encoder import get_video_encoder

class BatfdPlus(LightningModule):

    def __init__(self,
        v_encoder: str = "c3d", a_encoder: str = "cnn", frame_classifier: str = "lr",
        ve_features=(64, 96, 128, 128), ae_features=(32, 64, 64), v_cla_feature_in=256, a_cla_feature_in=256,
        boundary_features=(512, 128), boundary_samples=10, temporal_dim=512, max_duration=40,
        weight_frame_loss=2., weight_modal_bm_loss=1., weight_contrastive_loss=0.1, contrast_loss_margin=0.99,
        cbg_feature_weight=0.01, prb_weight_forward=1.,feature_dim=256, num_heads=8,
        weight_decay=0.0001, learning_rate=0.0002, distributed=False
    ):
        super().__init__()
        self.save_hyperparameters()

        self.cla_feature_in = v_cla_feature_in
        self.temporal_dim = temporal_dim

        self.video_encoder = get_video_encoder(v_cla_feature_in, temporal_dim, v_encoder, ve_features)
        self.audio_encoder = get_audio_encoder(a_cla_feature_in, temporal_dim, a_encoder, ae_features)

        # if frame_classifier == "lr":
        #     self.video_frame_classifier = FrameLogisticRegression(n_features=v_cla_feature_in)
        #     self.audio_frame_classifier = FrameLogisticRegression(n_features=a_cla_feature_in)

        # assert self.video_encoder and self.audio_encoder and self.video_frame_classifier and self.audio_frame_classifier

        assert self.video_encoder and self.audio_encoder
        assert v_cla_feature_in == a_cla_feature_in


        self.feature_dim = feature_dim
        self.concat_dim = feature_dim * 2   # = 2C

        # (1) Cross Attention: audio attends to video
        self.cross_attn_av = MultiheadAttention(
            embed_dim=feature_dim,   # C
            num_heads=num_heads,
            batch_first=True
        )

        # (2) Cross Attention: video attends to audio
        self.cross_attn_va = MultiheadAttention(
            embed_dim=feature_dim,   # C
            num_heads=num_heads,
            batch_first=True
        )

        # (3) Self-Attention on concatenated sequence: embed_dim = 2C
        self.self_attn = MultiheadAttention(
            embed_dim=self.concat_dim,  
            num_heads=num_heads,
            batch_first=True
        )

        # Complementary Boundary Generator in BSN++ mechanism

        self.fusion_comp_boundary_generator = NestedUNet(in_ch=self.concat_dim, out_ch=2)

        # Proposal Relation Block in BSN++ mechanism 
        self.fusion_boundary_module = BoundaryModulePlus(self.concat_dim, boundary_features, boundary_samples, temporal_dim,
            max_duration
        )

        if cbg_feature_weight > 0:
            self.cbg_fusion_start = True
        else:
            self.cbg_fusion_start = None

        self.frame_loss = MaskedFrameLoss(BCEWithLogitsLoss())
        self.contrast_loss = MaskedContrastLoss_czx(margin=contrast_loss_margin)
        self.bm_loss = MaskedBsnppLoss(cbg_feature_weight, prb_weight_forward)
        self.weight_frame_loss = weight_frame_loss
        self.weight_contrastive_loss = weight_contrastive_loss
        self.weight_decay = weight_decay
        self.learning_rate = learning_rate
        self.distributed = distributed

    def forward(self, video: Tensor, audio: Tensor) -> Sequence[Tensor]:
        a_features,  v_features = self.forward_features_czx(audio, video)

        # a_frame_cla = self.audio_frame_classifier(a_features)
        # v_frame_cla = self.video_frame_classifier(v_features)
        
        # cross_attention + concat + self_attention
        
        # 1. 转成 (B, T, C)
        a_seq = a_features.permute(0, 2, 1)
        v_seq = v_features.permute(0, 2, 1)

        # 2. Cross Attention
        # audio attends to video
        attn_av, _ = self.cross_attn_av(
            query=a_seq, key=v_seq, value=v_seq
        )  # (B,T,C)

        # video attends to audio
        attn_va, _ = self.cross_attn_va(
            query=v_seq, key=a_seq, value=a_seq
        )  # (B,T,C)

        # 3. Concat (embedding 维度拼接 → 2C)
        concat_seq = torch.cat([attn_av, attn_va], dim=-1)  # (B,T,2C)

        # 4. Self-Attention on concatenated features
        attn_final, _ = self.self_attn(
            concat_seq, concat_seq, concat_seq
        )  # (B,T,2C)
        # 5. 转回 (B, 2C, T)
        attention_final = attn_final.permute(0, 2, 1)

        # modal boundary module
        fusion_bm_map_p, fusion_bm_map_c, fusion_bm_map_p_c = self.fusion_boundary_module(attention_final)

        # complementary boundary generator
        if self.cbg_fusion_start is not None:
            fusion_cbg_feature, fusion_cbg_start, fusion_cbg_end = self.forward_fusion_cbg(attention_final)
        else:
            fusion_cbg_feature, fusion_cbg_start, fusion_cbg_end = None, None, None

        return (
            fusion_bm_map_p, fusion_bm_map_c, fusion_bm_map_p_c, fusion_cbg_start, fusion_cbg_end,
            v_features, a_features, # a_frame_cla, v_frame_cla
        )

    # def forward(self, video: Tensor, audio: Tensor) -> Sequence[Tensor]:
    #     a_bm_in, a_features, a_frame_cla, v_bm_in, v_features, v_frame_cla = self.forward_features(audio, video)

    #     # modal boundary module
    #     v_bm_map_p, v_bm_map_c, v_bm_map_p_c = self.video_boundary_module(v_bm_in)
    #     a_bm_map_p, a_bm_map_c, a_bm_map_p_c = self.audio_boundary_module(a_bm_in)

    #     # complementary boundary generator
    #     if self.cbg_fusion_start is not None:
    #         v_cbg_feature, v_cbg_start, v_cbg_end = self.forward_video_cbg(v_bm_in)
    #         a_cbg_feature, a_cbg_start, a_cbg_end = self.forward_audio_cbg(a_bm_in)
    #     else:
    #         v_cbg_feature, v_cbg_start, v_cbg_end = None, None, None
    #         a_cbg_feature, a_cbg_start, a_cbg_end = None, None, None

    #     # boundary map modal attention fusion
    #     fusion_bm_map_p = self.prb_fusion_p(v_bm_in, a_bm_in, v_bm_map_p, a_bm_map_p)
    #     fusion_bm_map_c = self.prb_fusion_c(v_bm_in, a_bm_in, v_bm_map_c, a_bm_map_c)
    #     fusion_bm_map_p_c = self.prb_fusion_p_c(v_bm_in, a_bm_in, v_bm_map_p_c, a_bm_map_p_c)

    #     # complementary boundary generator modal attention fusion
    #     if self.cbg_fusion_start is not None:
    #         fusion_cbg_start = self.cbg_fusion_start(v_bm_in, a_bm_in, v_cbg_start, a_cbg_start)
    #         fusion_cbg_end = self.cbg_fusion_end(v_bm_in, a_bm_in, v_cbg_end, a_cbg_end)
    #     else:
    #         fusion_cbg_start = None
    #         fusion_cbg_end = None

    #     return (
    #         fusion_bm_map_p, fusion_bm_map_c, fusion_bm_map_p_c, fusion_cbg_start, fusion_cbg_end,
    #         v_bm_map_p, v_bm_map_c, v_bm_map_p_c, v_cbg_start, v_cbg_end,
    #         a_bm_map_p, a_bm_map_c, a_bm_map_p_c, a_cbg_start, a_cbg_end,
    #         v_frame_cla, a_frame_cla, v_features, a_features, v_cbg_feature, a_cbg_feature
    #     )

    def forward_back(self, video: Tensor, audio: Tensor) -> Sequence[Optional[Tensor]]:
        if self.cbg_fusion_start is not None:
            # 1. 获取反向特征 (B, C, T)
            a_features, v_features = self.forward_features_czx(audio, video)

            # 2. 转成 (B, T, C)
            a_seq = a_features.permute(0, 2, 1)
            v_seq = v_features.permute(0, 2, 1)

            # 3. Cross Attention  (完全复制 forward 的逻辑)
            attn_av, _ = self.cross_attn_av(query=a_seq, key=v_seq, value=v_seq)
            attn_va, _ = self.cross_attn_va(query=v_seq, key=a_seq, value=a_seq)

            # 4. Concat → (B, T, 2C)
            concat_seq = torch.cat([attn_av, attn_va], dim=-1)

            # 5. Self Attention
            attn_final, _ = self.self_attn(concat_seq, concat_seq, concat_seq)

            # 回到 (B, 2C, T)
            attention_final = attn_final.permute(0, 2, 1)

            # 6. only compute fusion-level CBG backward output
            _, fusion_cbg_start_back, fusion_cbg_end_back = \
                self.forward_fusion_cbg(attention_final)

            return fusion_cbg_start_back, fusion_cbg_end_back
        else:
            return None, None

    def forward_features_czx(self, audio, video):
        # encoders
        v_features = self.video_encoder(video)
        a_features = self.audio_encoder(audio)

        return  a_features,  v_features

    def forward_features(self, audio, video):
        # encoders
        v_features = self.video_encoder(video)
        a_features = self.audio_encoder(audio)
        # frame classifiers
        v_frame_cla = self.video_frame_classifier(v_features)
        a_frame_cla = self.audio_frame_classifier(a_features)
        # concat classification result to features
        v_bm_in = torch.column_stack([v_features, v_frame_cla])
        a_bm_in = torch.column_stack([a_features, a_frame_cla])
        return a_bm_in, a_features, a_frame_cla, v_bm_in, v_features, v_frame_cla

    def forward_video_cbg(self, feature: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        cbg_prob, cbg_feature = self.video_comp_boundary_generator(feature)
        start = cbg_prob[:, 0, :].squeeze(1)
        end = cbg_prob[:, 1, :].squeeze(1)
        return cbg_feature, end, start

    def forward_audio_cbg(self, feature: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        cbg_prob, cbg_feature = self.audio_comp_boundary_generator(feature)
        start = cbg_prob[:, 0, :].squeeze(1)
        end = cbg_prob[:, 1, :].squeeze(1)
        return cbg_feature, end, start
    
    def forward_fusion_cbg(self, feature: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        cbg_prob, cbg_feature = self.fusion_comp_boundary_generator(feature)
        start = cbg_prob[:, 0, :].squeeze(1)
        end = cbg_prob[:, 1, :].squeeze(1)
        return cbg_feature, end, start

    def loss_fn(self,
        fusion_bm_map_p: Tensor, fusion_bm_map_c: Tensor, fusion_bm_map_p_c: Tensor,
        fusion_cbg_start: Tensor, fusion_cbg_end: Tensor,
        fusion_cbg_start_back: Tensor, fusion_cbg_end_back: Tensor,
        n_frames: Tensor, 
        # v_frame_cla: Tensor, a_frame_cla: Tensor,
        fusion_bm_label: Tensor, fusion_start_label: Tensor, fusion_end_label: Tensor,
        contrast_label, v_features, a_features,
        v_frame_label, a_frame_label,
    ) -> Dict[str, Tensor]:
        
        (
            fusion_bm_loss, fusion_cbg_loss, fusion_prb_loss, fusion_cbg_loss_forward, fusion_cbg_loss_backward, _
        ) = self.bm_loss(
            fusion_bm_map_p, fusion_bm_map_c, fusion_bm_map_p_c,
            fusion_cbg_start, fusion_cbg_end, fusion_cbg_start_back, fusion_cbg_end_back,
            fusion_bm_label, fusion_start_label, fusion_end_label, n_frames,
        )

        # v_frame_loss = self.frame_loss(v_frame_cla.squeeze(1), v_frame_label, n_frames)
        # a_frame_loss = self.frame_loss(a_frame_cla.squeeze(1), a_frame_label, n_frames)

        contrast_loss = torch.clip(self.contrast_loss(v_features, a_features, contrast_label, n_frames)
                                   , max=1.)

        loss = fusion_bm_loss + \
               self.weight_contrastive_loss * contrast_loss
            #    self.weight_frame_loss * (a_frame_loss + v_frame_loss) / 2 + \
               

        loss_dict = {
            "loss": loss, "fusion_bm_loss": fusion_bm_loss,"contrast_loss": contrast_loss,
            # "v_frame_loss": v_frame_loss, "a_frame_loss": a_frame_loss,
            "fusion_cbg_loss": fusion_cbg_loss, "fusion_prb_loss": fusion_prb_loss, 
            "fusion_cbg_loss_forward": fusion_cbg_loss_forward, "fusion_cbg_loss_backward": fusion_cbg_loss_backward,
        }
        return {k: v for k, v in loss_dict.items() if v is not None}

    def step(self, batch: Sequence[Tensor]) -> Dict[str, Tensor]:
        (
            video, audio, fusion_bm_label, fusion_start_label, fusion_end_label, n_frames,
            v_bm_label, a_bm_label, v_frame_label, a_frame_label, contrast_label,
            a_start_label, v_start_label, a_end_label, v_end_label
        ) = batch
 
        # forward
        (
            fusion_bm_map_p, fusion_bm_map_c, fusion_bm_map_p_c, fusion_cbg_start, fusion_cbg_end,
            v_features, a_features, # a_frame_cla, v_frame_cla,
        ) = self(video, audio)
        # BSN++ back
        video_back = torch.flip(video, dims=(2,))
        audio_back = torch.flip(audio, dims=(2,))
        (
            fusion_cbg_start_back, fusion_cbg_end_back,
        ) = self.forward_back(video_back, audio_back)

        # loss
        loss_dict = self.loss_fn(
            fusion_bm_map_p, fusion_bm_map_c, fusion_bm_map_p_c,
            fusion_cbg_start, fusion_cbg_end,
            fusion_cbg_start_back, fusion_cbg_end_back,
            n_frames,
            # v_frame_cla, a_frame_cla, 
            fusion_bm_label, fusion_start_label, fusion_end_label,
            contrast_label, v_features, a_features,
            v_frame_label, a_frame_label,
        )
        return loss_dict

    def training_step(self, batch: Optional[Union[Tensor, Sequence[Tensor]]] = None, batch_idx: Optional[int] = None,
        optimizer_idx: Optional[int] = None, hiddens: Optional[Tensor] = None
    ) -> Tensor:
        loss_dict = self.step(batch)

        self.log_dict({f"train_{k}": v for k, v in loss_dict.items()}, on_step=True, on_epoch=True,
            prog_bar=False, sync_dist=self.distributed)
        return loss_dict["loss"]

    def validation_step(self, batch: Optional[Union[Tensor, Sequence[Tensor]]] = None, batch_idx: Optional[int] = None,
        dataloader_idx: Optional[int] = None
    ) -> Tensor:
        loss_dict = self.step(batch)

        self.log_dict({f"val_{k}": v for k, v in loss_dict.items()}, on_step=True, on_epoch=True,
            prog_bar=False, sync_dist=self.distributed)
        return loss_dict["loss"]

    def predict_step(self, batch: Tensor, batch_idx: int, dataloader_idx: Optional[int] = None
    ) -> Tuple[
        Tensor, Optional[Tensor], Optional[Tensor],
        Tensor, Optional[Tensor], Optional[Tensor],
        Tensor, Optional[Tensor], Optional[Tensor]
    ]:
        video, audio, *_ = batch
        # forward
        (
            fusion_bm_map_p, fusion_bm_map_c, fusion_bm_map_p_c, fusion_cbg_start, fusion_cbg_end,
            v_features, a_features,a_frame_cla, v_frame_cla,
        ) = self(video, audio)

        # BSN++ back
        video_back = torch.flip(video, dims=(2,))
        audio_back = torch.flip(audio, dims=(2,))
        (
            fusion_cbg_start_back, fusion_cbg_end_back,
        ) = self.forward_back(video_back, audio_back)

        fusion_bm_map, start, end = self.post_process_predict(fusion_bm_map_p, fusion_bm_map_c, fusion_bm_map_p_c,
            fusion_cbg_start, fusion_cbg_end, fusion_cbg_start_back, fusion_cbg_end_back
        )


        return fusion_bm_map, start, end, 

    def post_process_predict(self,
        bm_map_p: Tensor, bm_map_c: Tensor, bm_map_p_c: Tensor,
        cbg_start: Tensor, cbg_end: Tensor,
        cbg_start_back: Tensor, cbg_end_back: Tensor
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:

        bm_map = (bm_map_p + bm_map_c + bm_map_p_c) / 3
        if self.cbg_fusion_start is not None:
            # 👉 自动判断维度
            if cbg_start.dim() == 2:
                # batch 模式 (B, T)
                start = torch.sqrt(cbg_start * torch.flip(cbg_end_back, dims=(1,)))
                end = torch.sqrt(cbg_end * torch.flip(cbg_start_back, dims=(1,)))
            else:
                # single video 模式 (T,)
                start = torch.sqrt(cbg_start * torch.flip(cbg_end_back, dims=(0,)))
                end = torch.sqrt(cbg_end * torch.flip(cbg_start_back, dims=(0,)))
        else:
            start = None
            end = None

        return bm_map, start, end

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.learning_rate, betas=(0.5, 0.9), weight_decay=self.weight_decay)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": ExponentialLR(optimizer, gamma=0.992),
                "monitor": "val_loss"
            }
        }

    @classmethod
    def get_meta_attr(cls, meta: Metadata, video: Tensor, audio: Tensor, label: Tuple[Tensor, Tensor, Tensor]):
        fusion_bm_label, fusion_start_label, fusion_end_label = label

        a_bm_label, v_bm_label = cls.gen_audio_video_labels(fusion_bm_label, meta)
        a_start_label, v_start_label = cls.gen_audio_video_labels(fusion_start_label, meta)
        a_end_label, v_end_label = cls.gen_audio_video_labels(fusion_end_label, meta)

        frame_label_real = torch.zeros(512)
        frame_label_fake = torch.zeros(512)
        for begin, end in meta.fake_periods:
            begin = int(begin * 25)
            end = int(end * 25)
            frame_label_fake[begin: end] = 1

        v_frame_label = frame_label_fake if meta.modify_video else frame_label_real
        a_frame_label = frame_label_fake if meta.modify_audio else frame_label_real

        contrast_label = 0 if meta.modify_audio or meta.modify_video else 1

        return [
            meta.video_frames, v_bm_label, a_bm_label, v_frame_label, a_frame_label, contrast_label,
            a_start_label, v_start_label, a_end_label, v_end_label
        ]
    
    @classmethod
    def get_meta_attr_czx(cls, meta: Metadata, video: Tensor, audio: Tensor, label: Tuple[Tensor, Tensor, Tensor]):
        fusion_bm_label, fusion_start_label, fusion_end_label = label

        a_bm_label, v_bm_label = cls.gen_audio_video_labels(fusion_bm_label, meta)
        a_start_label, v_start_label = cls.gen_audio_video_labels(fusion_start_label, meta)
        a_end_label, v_end_label = cls.gen_audio_video_labels(fusion_end_label, meta)

        frame_label_real = torch.zeros(512)
        frame_label_fake = torch.zeros(512)
        for begin, end in meta.fake_periods:
            begin = int(begin * 25)
            end = int(end * 25)
            frame_label_fake[begin: end] = 1

        v_frame_label = frame_label_fake if meta.modify_video else frame_label_real
        a_frame_label = frame_label_fake if meta.modify_audio else frame_label_real

        contrast_label = torch.ones(512)
        for begin, end in meta.fake_periods:
            begin = int(begin * 25)
            end = int(end * 25)
            contrast_label[begin: end] = 0

        return [
            meta.video_frames, v_bm_label, a_bm_label, v_frame_label, a_frame_label, contrast_label,
            a_start_label, v_start_label, a_end_label, v_end_label
        ]

    @classmethod
    def gen_audio_video_labels(cls, label_fake: Tensor, meta: Metadata):
        label_real = torch.zeros(label_fake.size(), dtype=label_fake.dtype, device=label_fake.device)
        v_label = label_fake if meta.modify_video else label_real
        a_label = label_fake if meta.modify_audio else label_real
        return a_label, v_label
