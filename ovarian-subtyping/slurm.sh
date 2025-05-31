python create_splits_seq.py --task task_UBC_histo_subtyping --seed 1 --label_frac 0.75 --k 10


srun --account your_account -t 72:00:00 -p gpu_partition -n 1 --gpus 1 --cpus-per-task=4 --mem=120G -M ALL \
/path/to/python -m CLAM.main \
--drop_out \
--early_stopping \
--lr 2e-4 \
--k 10 \
--label_frac 0.75 \
--exp_code task_UBC_histo_subtyping \
--weighted_sample \
--bag_loss ce \
--inst_loss svm \
--task task_UBC_histo_subtyping \
--model_type clam_sb \
--log_data --subtyping \
--data_root_dir /path/to/features/TRIDENT \
--split_dir /path/to/splits/task_UBC_histo_subtyping_75 \
--results_dir /path/to/results/baseline



# DIP
srun --account your_account -t 72:00:00 -p gpu_partition -n 1 --gpus 1 --cpus-per-task=4 --mem=120G -M ALL /path/to/python -m CLAM.main \
--drop_out \
--early_stopping \
--lr 2e-4 \
--k 10 \
--label_frac 0.75 \
--exp_code task_UBC_histo_subtyping_DIP_512 \
--weighted_sample \
--bag_loss ce \
--inst_loss svm \
--task task_UBC_histo_subtyping \
--model_type clam_dip_sb \
--original_feature_dim 512 \
--dip_k 64 \
--dip_hidden_dim 128 \
--log_data \
--subtyping \
--data_root_dir /path/to/features/TRIDENT \
--split_dir /path/to/splits/task_UBC_histo_subtyping_75 \
--results_dir /path/to/results

#Stochastic
srun --account your_account -t 72:00:00 -p gpu_partition -n 1 --gpus 1 --cpus-per-task=4 --mem=120G -M ALL \
/path/to/python -m CLAM.main \
--drop_out \
--early_stopping \
--lr 2e-4 \
--k 10 \
--label_frac 0.75 \
--exp_code task_UBC_histo_subtyping_StochasticAttentionSB_k_32 \
--weighted_sample \
--bag_loss ce \
--inst_loss svm \
--task task_UBC_histo_subtyping \
--model_type clam_stochastic_attention_sb \
--original_feature_dim 512 \
--attention_sample_k 32 \
--log_data \
--subtyping \
--data_root_dir /path/to/features/TRIDENT \
--split_dir /path/to/splits/task_UBC_histo_subtyping_75 \
--results_dir /path/to/results

#Multibranch
srun --account your_account -t 72:00:00 -p gpu_partition -n 1 --gpus 1 --cpus-per-task=4 --mem=120G -M ALL \
/path/to/python -m CLAM.main \
--drop_out \
--early_stopping \
--lr 2e-4 \
--k 10 \
--label_frac 0.75 \
--exp_code task_UBC_histo_subtyping_mb \
--weighted_sample \
--bag_loss ce \
--inst_loss svm \
--task task_UBC_histo_subtyping \
--model_type clam_mb \
--log_data --subtyping \
--data_root_dir /path/to/features/TRIDENT \
--split_dir /path/to/splits/task_UBC_histo_subtyping_75 \
--results_dir /path/to/results
