

get_dataset_paths() {
    local dataset_name=$1
    local id=$2
    local dump=$3
    case "$dataset_name" in
        
        esd) 
            MID_DIR=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/noisy
            SPK_GROUP_JSON=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/esd_simu_1113_wo_noise_filtered_data_spk_group.json
            DUMP_BASE_DIR=$dump/extracted
            test_set_num=4986
            ;;
        esd_Angry) 
            MID_DIR=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/noisy
            SPK_GROUP_JSON=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/esd_simu_1113_wo_noise_filtered_data_spk_group_Angry_$id.json
            DUMP_BASE_DIR=$dump/extracted
            test_set_num=4986
            ;;
        esd_Happy) 
            MID_DIR=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/noisy
            SPK_GROUP_JSON=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/esd_simu_1113_wo_noise_filtered_data_spk_group_Happy_$id.json
            DUMP_BASE_DIR=$dump/extracted
            test_set_num=4986
            ;;
        esd_Neutral) 
            MID_DIR=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/noisy
            SPK_GROUP_JSON=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/esd_simu_1113_wo_noise_filtered_data_spk_group_Neutral_$id.json
            DUMP_BASE_DIR=$dump/extracted
            test_set_num=4986
            ;;
        esd_Sad) 
            MID_DIR=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/noisy
            SPK_GROUP_JSON=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/esd_simu_1113_wo_noise_filtered_data_spk_group_Sad_$id.json
            DUMP_BASE_DIR=$dump/extracted
            test_set_num=4986
            ;;
        esd_Surprise) 
            MID_DIR=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/noisy
            SPK_GROUP_JSON=/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data/esd_simu_1113_wo_noise_filtered_data_spk_group_Surprise_$id.json
            DUMP_BASE_DIR=$dump/extracted
            test_set_num=4986
            ;;
        wsj)
            MID_DIR=/home/node55_tmpdata/Anonymous/EmoTSE/ESD/wsj0_2mix_min_8k/noisy
            SPK_GROUP_JSON=/home/node55_tmpdata/Anonymous/EmoTSE/ESD/wsj0_2mix_min_8k/spk_group.json
            DUMP_BASE_DIR=/home/node55_tmpdata/Anonymous/EmoTSE/ESD/wsj0_2mix_min_8k/extracted
            test_set_num=5982
            ;;
        libr2mix_clean_max)
            MID_DIR=/home/work_nfs15/fe_data/data/bsrnn-feats-tse-data/Libri2Mix/wav8k/max/test/mix_clean
            SPK_GROUP_JSON=/home/work_nfs15/fe_data/data/bsrnn-feats-tse-data/Libri2Mix/wav8k/max_mix_both.json
            DUMP_BASE_DIR=/home/node55_tmpdata/Anonymous/EmoTSE/ESD/libr2mix_clean_max/extracted
            ;;  
        ColdWar_001)
            MID_DIR=/home/node50_ssd/Anonymous/TSE_models/30083446/audio_chunks
            SPK_GROUP_JSON=/home/node50_ssd/Anonymous/TSE_models/30083446/001_spk_group.json
            DUMP_BASE_DIR=/home/node50_ssd/Anonymous/TSE_models/30083446/001_extracted
            ;;
        ColdWar_002)
            MID_DIR=/home/node50_ssd/Anonymous/TSE_models/30083446/audio_chunks
            SPK_GROUP_JSON=/home/node50_ssd/Anonymous/TSE_models/30083446/002_spk_group.json
            DUMP_BASE_DIR=/home/node50_ssd/Anonymous/TSE_models/30083446/002_extracted
            ;;
        *)
            echo "unknown dataset: $dataset_name"
            exit 1
            ;;
    esac
}

dataset=$1
exp_name=$2
ckpt_name=$3
spk_sim_throld=$4
export CUDA_VISIBLE_DEVICES=$5
id=$6
dump=$7

get_dataset_paths "$dataset" "$id" "$dump"

config_dir=chkpt/$exp_name
config=$config_dir/config.yaml
ckpt_path=$config_dir/$ckpt_name.pth.tar
dump_name=${dataset}_${id}_${exp_name//\//_}_${ckpt_name}_${spk_sim_throld}
dump_dir=$DUMP_BASE_DIR/$dump_name


python inference.py  \
                --config $config \
                --chkpt-path $ckpt_path \
                --mix_dir $MID_DIR \
                --spk_group_json $SPK_GROUP_JSON \
                --dump_dir $dump_dir \
                --spk_sim_throld $spk_sim_throld \