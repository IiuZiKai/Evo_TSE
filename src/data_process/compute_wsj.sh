
# dir=/home/node55_tmpdata/Anonymous/EmoTSE/ESD/esd_simu_1113_wo_noise_filtered_data
dir=/home/node55_tmpdata/Anonymous/EmoTSE/ESD/wsj0_2mix_min_8k
python /home/node50_ssd/Anonymous/TSE_models/toolkit/data_filter_tse/compute_sisdr_wsj.py $dir
python /home/node50_ssd/Anonymous/TSE_models/toolkit/data_filter_tse/analyse_detail.py $dir