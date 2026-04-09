
exp_name=$1
ckpt_name=$2
spk_sim_throld=$3
cuda=$4
dump=$5
ids=("2" "3" "4" "5" "6")

mkdir -p "$dump"

for id in "${ids[@]}"
do
    
    echo "test $dump"
    bash inference.sh esd_Neutral $exp_name $ckpt_name $spk_sim_throld $cuda $id $dump;
    bash compute.sh $dump;
    bash inference.sh esd_Angry $exp_name $ckpt_name $spk_sim_throld $cuda $id $dump;
    bash compute.sh $dump;
    bash inference.sh esd_Happy $exp_name $ckpt_name $spk_sim_throld $cuda $id $dump;
    bash compute.sh $dump;
    bash inference.sh esd_Sad $exp_name $ckpt_name $spk_sim_throld $cuda $id $dump;
    bash compute.sh $dump;
    bash inference.sh esd_Surprise $exp_name $ckpt_name $spk_sim_throld $cuda $id $dump;
    bash compute.sh $dump;
    
done



bash inference.sh wsj $exp_name $ckpt_name $spk_sim_throld $cuda 0 0;
bash compute_wsj.sh