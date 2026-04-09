import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import random
import torchaudio
import sys
import os


from models.local.PositionalEncoding import PositionalEncoding
from models.local.TFgridnet import GridNetV2Block

EPS = 1e-8


class Tar_Model(nn.Module):

    def __init__(
        self,
        stft,
        istft,
        real_att,
        n_freqs,
        hidden_channels,
        n_head,
        emb_dim,
        emb_ks,
        emb_hs,
        shuffle_aux=False,
        kv_chunk_win=[10],
        num_layers=6,
        eps = 1e-5,
        shuffle_during_eval=False,
       
    ):
        super(Tar_Model, self).__init__()
        self.num_layers = num_layers
        self.shuffle_aux = shuffle_aux
        self.shuffle_during_eval = shuffle_during_eval
        if shuffle_aux:
            # 确保kv_chunk_win是列表
            if isinstance(kv_chunk_win, list):
                self.kv_chunk_win = kv_chunk_win
            else:
                self.kv_chunk_win = [kv_chunk_win]
        self.stft = stft
        self.istft = istft

        self.att = real_att
        
       

        t_ksize = 3
        ks, padding = (t_ksize, 3), (t_ksize // 2, 1)

        self.conv = nn.Sequential(
            nn.Conv2d(2, emb_dim, ks, padding=padding),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )
        self.deconv = nn.ConvTranspose2d(2*emb_dim, 2, ks, padding=padding)

        
        self.dual_mdl = nn.ModuleList([])
        for i in range(num_layers):
            self.dual_mdl.append(
                copy.deepcopy(
                    GridNetV2Block(
                        2*emb_dim,
                        emb_ks,
                        emb_hs,
                        n_freqs,
                        hidden_channels,
                        n_head,
                        approx_qk_dim=512,
                        activation="prelu",
                    )
                )
            )

    def _shuffle_aux_features(self, current_aux):
        """
        对current_aux进行shuffle处理：变换到STFT域，分chunk后shuffle，再变换回wav域
        
        Args:
            current_aux: (B, T) - 当前aux特征
            
        Returns:
            current_aux_shuffled: (B, T) - shuffle后的aux特征
        """
        if self.kv_chunk_win is None:
            raise ValueError("shuffle_aux=True requires kv_chunk_win to be set (not None)")
        
        # 归一化current_aux
        current_aux_std = current_aux.std(dim=1, keepdim=True)
        current_aux_norm = current_aux / (current_aux_std + EPS)
        
        # STFT变换到频域: (B, T) -> (B, F, T)
        aux_spec_raw = self.stft(current_aux_norm.unsqueeze(1))[-1]  # (B, 1, F, T) 或 (B, F, T)
        if aux_spec_raw.dim() == 4:
            aux_spec = aux_spec_raw.squeeze(1)  # (B, F, T)
        else:
            aux_spec = aux_spec_raw  # (B, F, T)
        
        B, F, T_spec = aux_spec.shape
        # 从kv_chunk_win列表中随机选择一个值
        chunk_win = random.choice(self.kv_chunk_win)
        # import pdb;pdb.set_trace()
        # 计算chunk数量
        num_chunks = T_spec // chunk_win
        if num_chunks > 0:
            # 截取到完整的chunk数量
            valid_frames = num_chunks * chunk_win
            aux_spec_valid = aux_spec[:, :, :valid_frames]  # (B, F, valid_frames)
            
            # 分chunk: (B, F, valid_frames) -> (B, F, num_chunks, chunk_win)
            aux_spec_chunks = aux_spec_valid.reshape(B, F, num_chunks, chunk_win)
            
            # 对每个batch分别shuffle chunks
            aux_spec_chunks_shuffled = []
            for b in range(B):
                # 创建shuffle索引
                shuffle_indices = torch.randperm(num_chunks, device=aux_spec.device)
                # 对chunks进行shuffle: (F, num_chunks, chunk_win)
                aux_spec_chunks_shuffled.append(aux_spec_chunks[b, :, shuffle_indices, :])
            
            # 堆叠: (B, F, num_chunks, chunk_win)
            aux_spec_chunks_shuffled = torch.stack(aux_spec_chunks_shuffled, dim=0)
            
            # 重新组合: (B, F, num_chunks, chunk_win) -> (B, F, valid_frames)
            aux_spec_shuffled = aux_spec_chunks_shuffled.reshape(B, F, valid_frames)
            
            # 如果原始T_spec > valid_frames，需要填充剩余部分
            if T_spec > valid_frames:
                # 使用原始aux_spec的剩余部分（不shuffle）
                aux_spec_remainder = aux_spec[:, :, valid_frames:]  # (B, F, T_spec - valid_frames)
                aux_spec_shuffled = torch.cat([aux_spec_shuffled, aux_spec_remainder], dim=2)  # (B, F, T_spec)
        else:
            # 如果chunk数量为0，不进行shuffle
            aux_spec_shuffled = aux_spec
        
        # iSTFT转回时域: (B, F, T_spec) -> (B, T)
        aux_spec_shuffled_real = aux_spec_shuffled.real  # (B, F, T_spec)
        aux_spec_shuffled_imag = aux_spec_shuffled.imag  # (B, F, T_spec)
        current_aux_shuffled = self.istft((aux_spec_shuffled_real, aux_spec_shuffled_imag), input_type="real_imag")  # (B, T)
        
        # 恢复归一化
        current_aux_shuffled = current_aux_shuffled * current_aux_std  # (B, T)
        
        return current_aux_shuffled

    def declip(self,audio,clipping_threshold=0.99):
       
        if torch.any(torch.abs(audio) > clipping_threshold):
            maxamplevel = torch.max(torch.abs(audio)) / (clipping_threshold-EPS)
            audio = audio / maxamplevel
        return audio


    def forward(self, input, aux):
        # import pdb;pdb.set_trace()
        if self.shuffle_aux and self.training:
            # print("Shuffling auxiliary features during training...")
            # print(self.kv_chunk_win)
            aux = self._shuffle_aux_features(aux)
        
        if self.shuffle_aux and (not self.training) and self.shuffle_during_eval:
            aux = self._shuffle_aux_features(aux)
            
        # [B, N, L]
        input = input.unsqueeze(1)
        aux  = aux.unsqueeze(1)

        std = input.std(dim=(1, 2), keepdim=True)
        input = input / std

        mix_c = self.stft(input)[-1]
        # import pdb;pdb.set_trace()
        aux_c = self.stft(aux / aux.std(dim=(1, 2), keepdim=True))[-1]

        mix_ri = torch.cat([mix_c.real, mix_c.imag],dim = 1)
        mix_ri = mix_ri.permute(0,1,3,2).contiguous()

        aux_ri = torch.cat([aux_c.real, aux_c.imag],dim = 1)
        aux_ri = aux_ri.permute(0,1,3,2).contiguous()
        
        mix_ri = self.conv(mix_ri)
        aux_ri = self.conv(aux_ri)

        aux_ri = self.att(mix_ri, aux_ri)

        x = torch.cat([mix_ri,aux_ri], dim=1)


        for i in range(self.num_layers):

            x = self.dual_mdl[i](x)
        
        x = self.deconv(x)

        out_r = x[:,0,:,:].permute(0,2,1).contiguous()
        out_i = x[:,1,:,:].permute(0,2,1).contiguous()

        est_source = self.istft((out_r, out_i), input_type="real_imag").unsqueeze(1)

        est_source = est_source * std

        return est_source.squeeze(1)