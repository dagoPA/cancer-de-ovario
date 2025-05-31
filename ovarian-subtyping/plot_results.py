import os
import glob
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import csv
from sklearn.metrics import (
	cohen_kappa_score,
	balanced_accuracy_score,
	roc_auc_score,
	average_precision_score,
	roc_curve,
	precision_recall_curve,
	auc
)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm

# Import for Critical Difference Diagram
import scikit_posthocs as sp
from scipy.stats import rankdata
# La siguiente importación es la que define la función que estás usando:
from scikit_posthocs._plotting import critical_difference_diagram as plot_critical_difference
import pandas as pd  # Asegurarse de que pandas está importado

# --- Configuration ---
# IMPORTANT: Replace this with the actual path to your results directory
# For example: ROOT_RESULTS_DIR = "/path/to/your/experiments/ovarian_subtyping/results"
# Using a placeholder if the original path isn't accessible in this environment
if os.path.exists("/autofs/space/crater_001/projects/microscopic_pathology/experiments/ovarian_subtyping/results"):
	ROOT_RESULTS_DIR = "/autofs/space/crater_001/projects/microscopic_pathology/experiments/ovarian_subtyping/results"
else:
	# Fallback to a dummy directory in the current working directory if the original path doesn't exist
	# You SHOULD replace this with your actual results path.
	ROOT_RESULTS_DIR = os.path.join(os.getcwd(), "dummy_ovarian_subtyping_results")
	# Create some dummy structure for the script to run without error if the path is indeed a placeholder
	if not os.path.exists(ROOT_RESULTS_DIR):
		os.makedirs(ROOT_RESULTS_DIR)
		# Create a dummy task directory (these won't be processed unless specified in SPECIFIC_TASK_DIRS_TO_PROCESS)
		dummy_task_dir = os.path.join(ROOT_RESULTS_DIR, "task_dummy_HCC_vs_ICC")
		os.makedirs(dummy_task_dir, exist_ok=True)
		dummy_data_content = {}
		for i in range(50):
			pred_prob = np.random.rand()
			true_label = np.random.randint(0, 2)
			dummy_data_content[f"slide_{i}"] = {
				"prob": np.array([[1 - pred_prob, pred_prob]]),
				"label": true_label,
				"pred": 1 if pred_prob > 0.5 else 0
			}
		with open(os.path.join(dummy_task_dir, "split_0_results.pkl"), "wb") as f_dummy:
			pickle.dump(dummy_data_content, f_dummy)
		dummy_task_dir_2 = os.path.join(ROOT_RESULTS_DIR, "task_dummy_MIA_vs_AIS")
		os.makedirs(dummy_task_dir_2, exist_ok=True)
		dummy_data_content_2 = {}
		for i in range(50):
			pred_prob = np.random.rand() * 0.8
			true_label = np.random.randint(0, 2)
			dummy_data_content_2[f"slide_{i}"] = {
				"prob": np.array([[1 - pred_prob, pred_prob]]),
				"label": true_label,
				"pred": 1 if pred_prob > 0.5 else 0
			}
		with open(os.path.join(dummy_task_dir_2, "split_0_results.pkl"), "wb") as f_dummy_2:
			pickle.dump(dummy_data_content_2, f_dummy_2)
		print(
			f"⚠️ WARNING: Using dummy data path: {ROOT_RESULTS_DIR}. Please set ROOT_RESULTS_DIR to your actual results path.")

N_BOOTSTRAPS_FOR_SCALAR_METRICS = 1000  # Debería ser >=1000 para resultados reales
N_BOOTSTRAPS_FOR_CURVES = 1000  # Debería ser >=100 para CIs de curvas estables
ALPHA = 0.05  # Alpha se usará para interpretar la significancia, aunque no se pase a plot_critical_difference

# --- Output Directories ---
COMPARATIVE_PLOTS_DIR = os.path.join(ROOT_RESULTS_DIR, "plots")
os.makedirs(COMPARATIVE_PLOTS_DIR, exist_ok=True)
AGGREGATED_CSV_FILE = os.path.join(COMPARATIVE_PLOTS_DIR,
                                   "resumen_metricas_todas_tareas_ext_con_ic.csv")

print(f"ℹ️ Root results directory: {ROOT_RESULTS_DIR}")
print(f"ℹ️ Comparative plots will be saved in: {COMPARATIVE_PLOTS_DIR}")
print(f"ℹ️ Aggregated metrics CSV will be saved as: {AGGREGATED_CSV_FILE}")

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (13, 10)
plt.rcParams['font.size'] = 9
plt.rcParams['figure.dpi'] = 100

# --- Task Name Mapping for Plots ---
TASK_NAME_MAPPING = {
	"task_UBC_histo_subtyping_DIP_512_s1": "Poda Dinámica de Instancias",
	"task_UBC_histo_subtyping_mb_s1": "Multi Ramas de atención",
	"task_UBC_histo_subtyping_s1": "Una Rama de Atención",
	"task_UBC_histo_subtyping_StochasticAttentionSB_k_16_s1": "Atención Estocástica k=16",
	"task_UBC_histo_subtyping_StochasticAttentionSB_k_32_s1": "Atención Estocástica k=32",
	"task_UBC_histo_subtyping_StochasticAttentionSB_k_4_s1": "Atención Estocástica k=4"
}

VALOR_NO_DISPONIBLE = "N/D"


def get_display_task_name(original_task_name, mapping_dict):
	default_short_name = original_task_name.replace("task_UBC_histo_subtyping_", "").replace("task_", "")
	return mapping_dict.get(original_task_name, default_short_name)


def load_task_data(task_path, pkl_files_to_process=None):
	all_labels, all_probs = [], []
	if not os.path.isdir(task_path):
		print(f"  ⚠️ Task directory not found: {task_path}")
		return None, None, None, None, None
	if pkl_files_to_process is None:
		files_iterable = glob.glob(os.path.join(task_path, "split_*_results.pkl"))
		if not files_iterable:
			print(f"  ⚠️ No .pkl files found in {task_path} for pattern 'split_*_results.pkl'")
			return None, None, None, None, None
	else:
		files_iterable = pkl_files_to_process
		if not files_iterable:
			print(f"  ⚠️ No .pkl files provided in pkl_files_to_process.")
			return None, None, None, None, None
	loaded_any_data = False
	for pkl_file_path in sorted(files_iterable):
		try:
			with open(pkl_file_path, 'rb') as f:
				results = pickle.load(f)
				for _, data in results.items():
					if 'label' in data and 'prob' in data:
						all_labels.append(data['label'])
						all_probs.append(np.array(data['prob']).squeeze())
						loaded_any_data = True
					else:
						print(f"  ⚠️ Missing 'label' or 'prob' in an item within {pkl_file_path}")
		except Exception as e:
			context_msg = f"from {os.path.basename(pkl_file_path)}" if pkl_files_to_process else f"in {task_path}"
			print(f"  ❌ Error loading {context_msg}: {e}")
			continue
	if not loaded_any_data or not all_labels:
		print(f"  ⚠️ No data loaded or no labels found for task: {os.path.basename(task_path)}")
		return None, None, None, None, None
	y_true_agg = np.array(all_labels)
	try:
		if not all_probs: return None, None, None, None, None
		target_n_cols = -1
		valid_prob_shapes = []
		for p_item in all_probs:
			p_arr_temp = np.array(p_item)
			if p_arr_temp.ndim == 1 and p_arr_temp.size > 0:
				valid_prob_shapes.append(p_arr_temp.size)
			elif p_arr_temp.ndim == 2 and p_arr_temp.shape[0] == 1 and p_arr_temp.shape[1] > 0:
				valid_prob_shapes.append(p_arr_temp.shape[1])
			elif p_arr_temp.ndim == 0:
				valid_prob_shapes.append(1)
		if not valid_prob_shapes:
			print(f"  ❌ No valid probability shapes found for task {os.path.basename(task_path)}.")
			return None, None, None, None, None
		unique_shapes = sorted(list(set(valid_prob_shapes)))
		if len(unique_shapes) > 1 and 1 in unique_shapes and 2 in unique_shapes:
			target_n_cols = 2
		elif unique_shapes:
			target_n_cols = max(unique_shapes)
		else:
			target_n_cols = -1
		if target_n_cols == -1:
			print(f"  ❌ Could not determine target_n_cols for task {os.path.basename(task_path)}.")
			return None, None, None, None, None
		processed_probs = []
		for p_arr_orig in all_probs:
			p_arr_np = np.array(p_arr_orig)
			if p_arr_np.ndim == 0:
				p_arr_np = p_arr_np.reshape(1, 1)
			elif p_arr_np.ndim == 1:
				p_arr_np = p_arr_np.reshape(1, -1)
			if p_arr_np.shape[1] == 1 and target_n_cols == 2:
				prob_class_1 = p_arr_np[0, 0]
				p_arr_np = np.array([[1 - prob_class_1, prob_class_1]])
			elif p_arr_np.shape[1] != target_n_cols:
				print(
					f"  ❌ Shape mismatch: prob has {p_arr_np.shape[1]} cols, expected {target_n_cols} for task {os.path.basename(task_path)}. Skipping. Original shape: {np.array(p_arr_orig).shape}")
				continue
			processed_probs.append(p_arr_np)
		if not processed_probs:
			print(f"  ❌ No probabilities could be processed for task {os.path.basename(task_path)}.")
			return None, None, None, None, None
		y_prob_agg = np.vstack(processed_probs)
	except ValueError as e_stack:
		prob_shapes_str = str([np.array(p).shape for p in all_probs[:5]]) + "..." if all_probs else "[]"
		print(
			f"  ❌ Error during np.vstack for task {os.path.basename(task_path)}: {e_stack}. Processed (first 5): {[p.shape for p in processed_probs[:5]] if processed_probs else '[]'}. Original (first 5): {prob_shapes_str}")
		return None, None, None, None, None
	if y_true_agg.shape[0] != y_prob_agg.shape[0]:
		print(
			f"  ❌ Mismatch num labels ({y_true_agg.shape[0]}) and probs ({y_prob_agg.shape[0]}) for task {os.path.basename(task_path)}.")
		return None, None, None, None, None
	if y_prob_agg.shape[1] == 1:
		y_pred_agg = (y_prob_agg > 0.5).astype(int).squeeze()
		task_num_classes = 2
		y_prob_temp = np.zeros((y_prob_agg.shape[0], 2));
		y_prob_temp[:, 1] = y_prob_agg[:, 0];
		y_prob_temp[:, 0] = 1 - y_prob_agg[:, 0]
		y_prob_agg = y_prob_temp
	elif y_prob_agg.ndim == 2:
		y_pred_agg = np.argmax(y_prob_agg, axis=1)
		task_num_classes = y_prob_agg.shape[1]
		if task_num_classes == 0:
			print(f"  ❌ task_num_classes is 0 for task {os.path.basename(task_path)}.")
			return None, None, None, None, None
	else:
		print(f"  ❌ Unexpected y_prob_agg dimensions: {y_prob_agg.ndim} for task {os.path.basename(task_path)}.")
		return None, None, None, None, None
	task_classes_arr = np.arange(task_num_classes)
	unique_true_labels = np.unique(y_true_agg)
	if not np.all(np.isin(unique_true_labels, task_classes_arr)):
		print(
			f"  ⚠️ Warning: True labels in task {os.path.basename(task_path)} ({unique_true_labels}) outside expected range ({task_classes_arr}).")
	return y_true_agg, y_prob_agg, y_pred_agg, task_classes_arr, task_num_classes


def auc_macro_ovr_wrapper(y_true, y_prob, task_classes_arr, **kwargs):
	if task_classes_arr is None or len(task_classes_arr) < 2 or y_prob.shape[1] < 2 or len(
		np.unique(y_true)) < 2: return np.nan
	try:
		return roc_auc_score(y_true, y_prob, average='macro', multi_class='ovr', labels=task_classes_arr)
	except ValueError:
		return np.nan


def aupr_macro_explicit_wrapper(y_true, y_prob, task_classes_arr, **kwargs):
	return aupr_macro_explicit(y_true, y_prob, task_classes_arr)


def auc_micro_wrapper(y_true, y_prob, task_classes_arr, **kwargs):
	if task_classes_arr is None or len(task_classes_arr) == 0: return np.nan
	valid_indices = np.isin(y_true, task_classes_arr);
	valid_y_true = y_true[valid_indices];
	valid_y_prob = y_prob[valid_indices]
	if len(valid_y_true) == 0 or valid_y_prob.shape[0] == 0: return np.nan
	try:
		y_true_bin = label_binarize(valid_y_true, classes=task_classes_arr)
		if y_true_bin.shape[1] != len(task_classes_arr):
			temp_bin_safer = np.zeros((len(valid_y_true), len(task_classes_arr)))
			for i, c_v in enumerate(task_classes_arr): temp_bin_safer[:, i] = (valid_y_true == c_v).astype(int)
			y_true_bin = temp_bin_safer
		if y_true_bin.shape[1] != valid_y_prob.shape[1]: return np.nan
		if y_true_bin.size == 0 or valid_y_prob.size == 0: return np.nan
		if len(np.unique(y_true_bin.ravel())) < 2: return np.nan
		return roc_auc_score(y_true_bin.ravel(), valid_y_prob.ravel())
	except ValueError:
		return np.nan


def aupr_micro_wrapper(y_true, y_prob, task_classes_arr, **kwargs):
	if task_classes_arr is None or len(task_classes_arr) == 0: return np.nan
	valid_indices = np.isin(y_true, task_classes_arr);
	valid_y_true = y_true[valid_indices];
	valid_y_prob = y_prob[valid_indices]
	if len(valid_y_true) == 0 or valid_y_prob.shape[0] == 0: return np.nan
	try:
		y_true_bin = label_binarize(valid_y_true, classes=task_classes_arr)
		if y_true_bin.shape[1] != len(task_classes_arr):
			temp_bin_safer = np.zeros((len(valid_y_true), len(task_classes_arr)))
			for i, c_v in enumerate(task_classes_arr): temp_bin_safer[:, i] = (valid_y_true == c_v).astype(int)
			y_true_bin = temp_bin_safer
		if y_true_bin.shape[1] != valid_y_prob.shape[1]: return np.nan
		if y_true_bin.size == 0 or valid_y_prob.size == 0: return np.nan
		if np.sum(y_true_bin.ravel()) == 0: return np.nan
		return average_precision_score(y_true_bin.ravel(), valid_y_prob.ravel())
	except ValueError:
		return np.nan


def cohen_kappa_wrapper(y_true, y_pred, task_classes_arr, **kwargs):
	try:
		return cohen_kappa_score(y_true, y_pred, labels=task_classes_arr if task_classes_arr is not None and len(
			task_classes_arr) >= 2 else None)
	except ValueError:
		return np.nan


def balanced_accuracy_wrapper(y_true, y_pred, task_classes_arr, **kwargs):
	if len(np.unique(y_true)) < 1: return np.nan
	try:
		return balanced_accuracy_score(y_true, y_pred)
	except ValueError:
		return np.nan


def bootstrap_scalar_metric(y_true, y_pred_or_prob, metric_func_wrapper, n_bootstraps, task_classes_arr=None,
                            **metric_kwargs_for_original_call):
	n_samples = len(y_true)
	if n_samples == 0: return np.nan, np.nan, np.nan, []
	bootstrapped_scores = [];
	original_score = np.nan
	kwargs_for_metric = {'task_classes_arr': task_classes_arr, **metric_kwargs_for_original_call}
	data_for_metric = y_pred_or_prob
	try:
		original_score = metric_func_wrapper(y_true, data_for_metric, **kwargs_for_metric)
	except Exception:
		original_score = np.nan
	for _ in range(n_bootstraps):
		indices = np.random.choice(n_samples, n_samples, replace=True)
		y_true_sample = y_true[indices]
		y_data_sample = data_for_metric[indices] if data_for_metric.ndim == 1 else data_for_metric[indices, :]
		if len(y_true_sample) == 0: bootstrapped_scores.append(np.nan); continue
		try:
			score = metric_func_wrapper(y_true_sample, y_data_sample, **kwargs_for_metric)  # Pass same kwargs
			bootstrapped_scores.append(score)
		except Exception:
			bootstrapped_scores.append(np.nan)
	valid_scores = [s for s in bootstrapped_scores if not np.isnan(s)]
	if not valid_scores: return original_score, np.nan, np.nan, bootstrapped_scores
	lower_bound = np.percentile(valid_scores, (ALPHA / 2) * 100)
	upper_bound = np.percentile(valid_scores, (1 - ALPHA / 2) * 100)
	return original_score, lower_bound, upper_bound, bootstrapped_scores


def aupr_macro_explicit(y_true, y_prob, task_classes_arr):
	if task_classes_arr is None or len(task_classes_arr) < 2 or y_prob.shape[1] != len(task_classes_arr): return np.nan
	valid_indices = np.isin(y_true, task_classes_arr);
	y_true_filtered = y_true[valid_indices];
	y_prob_filtered = y_prob[valid_indices]
	if len(y_true_filtered) == 0: return np.nan
	try:
		y_true_bin = label_binarize(y_true_filtered, classes=task_classes_arr)
		if y_true_bin.shape[1] < len(task_classes_arr):  # Handle cases where not all classes are in y_true_filtered
			temp_bin_safer = np.zeros((len(y_true_filtered), len(task_classes_arr)))
			present_classes, _ = np.unique(y_true_filtered, return_inverse=True)
			for orig_cls_val in present_classes:
				target_col_idx_list = [idx for idx, val in enumerate(task_classes_arr) if val == orig_cls_val]
				if target_col_idx_list: temp_bin_safer[y_true_filtered == orig_cls_val, target_col_idx_list[0]] = 1
			y_true_bin = temp_bin_safer
		if y_true_bin.shape[1] != y_prob_filtered.shape[1]: return np.nan
	except ValueError:
		return np.nan
	ap_scores = []
	for i in range(len(task_classes_arr)):
		y_t_c, y_p_c = y_true_bin[:, i], y_prob_filtered[:, i]
		if np.sum(y_t_c) == 0:
			ap_scores.append(np.nan)  # No positive samples for this class
		elif len(np.unique(y_t_c)) < 2:  # All samples are of one type for this class
			ap_scores.append(average_precision_score(y_t_c, y_p_c) if np.all(y_t_c == 1) else np.nan)
		else:
			try:
				ap_scores.append(average_precision_score(y_t_c, y_p_c))
			except ValueError:
				ap_scores.append(np.nan)
	valid_ap = [s for s in ap_scores if not np.isnan(s)]
	return np.mean(valid_ap) if valid_ap else np.nan


def get_macro_curve_data_with_ci(y_true_task, y_prob_task, task_classes_arr, task_num_classes, curve_type='roc'):
	base_points = np.linspace(0, 1, 101)
	task_bootstrap_macro_curves, task_bootstrap_macro_areas = [], []
	if task_num_classes == 0 or task_classes_arr is None or len(task_classes_arr) == 0 or y_prob_task.shape[
		1] != task_num_classes:
		return base_points, *(np.full_like(base_points, np.nan),) * 3, *(np.nan,) * 3
	desc_tqdm = f"Remuestreando curvas Macro {curve_type.upper()}"
	for _ in tqdm(range(N_BOOTSTRAPS_FOR_CURVES), desc=desc_tqdm, leave=False, ncols=100):
		indices = np.random.choice(len(y_true_task), len(y_true_task), replace=True)
		y_true_sample, y_prob_sample = y_true_task[indices], y_prob_task[indices, :]
		sample_mask = np.isin(y_true_sample, task_classes_arr)
		y_true_sample_filt, y_prob_sample_filt = y_true_sample[sample_mask], y_prob_sample[sample_mask]
		if len(y_true_sample_filt) == 0:
			task_bootstrap_macro_curves.append(np.full_like(base_points, np.nan));
			task_bootstrap_macro_areas.append(np.nan);
			continue
		try:
			y_true_bin_sample = label_binarize(y_true_sample_filt, classes=task_classes_arr)
			if y_true_bin_sample.shape[1] < task_num_classes:
				temp_bin = np.zeros((len(y_true_sample_filt), task_num_classes))
				for i_cls, cls_val in enumerate(task_classes_arr): temp_bin[:, i_cls] = (
							y_true_sample_filt == cls_val).astype(int)
				y_true_bin_sample = temp_bin
			if y_true_bin_sample.shape[1] != task_num_classes:
				task_bootstrap_macro_curves.append(np.full_like(base_points, np.nan));
				task_bootstrap_macro_areas.append(np.nan);
				continue
		except ValueError:
			task_bootstrap_macro_curves.append(np.full_like(base_points, np.nan)); task_bootstrap_macro_areas.append(
				np.nan); continue
		current_bootstrap_per_class_curves, current_bootstrap_per_class_areas = [], []
		for i in range(task_num_classes):
			y_t_c_sample, y_p_c_sample = y_true_bin_sample[:, i], y_prob_sample_filt[:, i]
			m1_v, m2_v, area_v, interp_m2 = np.nan, np.nan, np.nan, np.full_like(base_points, np.nan)
			if len(np.unique(y_t_c_sample)) < 2:
				if curve_type == 'pr' and np.all(y_t_c_sample == 1) and np.sum(y_t_c_sample) > 0:
					try:
						area_v = average_precision_score(y_t_c_sample, y_p_c_sample)
					except ValueError:
						area_v = np.nan
					try:
						m2_pr_t, m1_pr_t, _ = precision_recall_curve(y_t_c_sample, y_p_c_sample)
						if len(m1_pr_t) > 0 and len(m2_pr_t) > 0: m1_v, m2_v = m1_pr_t, m2_pr_t
					except ValueError:
						pass
			else:
				if curve_type == 'roc':
					try:
						m1, m2, _ = roc_curve(y_t_c_sample, y_p_c_sample)
						if len(m1) > 1 and len(m2) > 1: area_v = auc(m1, m2); m1_v, m2_v = m1, m2
					except ValueError:
						pass
				elif curve_type == 'pr' and np.sum(y_t_c_sample) > 0:
					try:
						m2_pr, m1_pr, _ = precision_recall_curve(y_t_c_sample, y_p_c_sample)
						if len(m1_pr) > 0 and len(m2_pr) > 0: area_v = average_precision_score(y_t_c_sample,
						                                                                       y_p_c_sample); m1_v, m2_v = m1_pr, m2_pr
					except ValueError:
						pass
			if isinstance(m1_v, np.ndarray) and isinstance(m2_v, np.ndarray) and len(m1_v) > 1:
				s_idx = np.argsort(m1_v);
				s_m1, s_m2 = m1_v[s_idx], m2_v[s_idx]
				u_m1, u_idx = np.unique(s_m1, return_index=True)
				interp_m2 = np.interp(base_points, u_m1, s_m2[u_idx])
				if curve_type == 'roc':
					interp_m2[base_points == 0], interp_m2[base_points == 1] = 0.0, 1.0
				elif curve_type == 'pr' and u_m1[0] == 0.0:
					interp_m2[base_points == 0] = s_m2[u_idx[0]]
			current_bootstrap_per_class_curves.append(interp_m2)
			current_bootstrap_per_class_areas.append(area_v)
		valid_c_b = [c for c in current_bootstrap_per_class_curves if not np.all(np.isnan(c))]
		task_bootstrap_macro_curves.append(
			np.nanmean(np.array(valid_c_b), axis=0) if valid_c_b else np.full_like(base_points, np.nan))
		valid_a_b = [a for a in current_bootstrap_per_class_areas if not np.isnan(a)]
		task_bootstrap_macro_areas.append(np.nanmean(valid_a_b) if valid_a_b else np.nan)
	if not task_bootstrap_macro_curves: return base_points, *(np.full_like(base_points, np.nan),) * 3, *(np.nan,) * 3
	valid_b_c_ci = np.array([c for c in task_bootstrap_macro_curves if not np.all(np.isnan(c))])
	valid_b_a_ci = np.array([a for a in task_bootstrap_macro_areas if not np.isnan(a)])
	mean_c, low_c, up_c = (np.full_like(base_points, np.nan),) * 3
	if valid_b_c_ci.size > 0:
		mean_c = np.nanmean(valid_b_c_ci, axis=0)
		low_c = np.nanpercentile(valid_b_c_ci, (ALPHA / 2) * 100, axis=0)
		up_c = np.nanpercentile(valid_b_c_ci, 100 - (ALPHA / 2) * 100, axis=0)
	mean_a, low_a, up_a = (np.nan,) * 3
	if valid_b_a_ci.size > 0:
		mean_a = np.nanmean(valid_b_a_ci)
		low_a = np.nanpercentile(valid_b_a_ci, (ALPHA / 2) * 100)
		up_a = np.nanpercentile(valid_b_a_ci, 100 - (ALPHA / 2) * 100)
	return base_points, mean_c, low_c, up_c, mean_a, low_a, up_a


def process_task(task_path, task_name_original):
	y_true, y_prob, y_pred, classes_arr, num_classes = load_task_data(task_path)
	display_name = get_display_task_name(task_name_original, TASK_NAME_MAPPING)
	empty_plot = {"task_name": task_name_original, "valid": False,
	              "roc": {"x": np.linspace(0, 1, 101), "y_mean": np.nan, "y_low": np.nan, "y_up": np.nan,
	                      "macro_area_mean": np.nan, "macro_area_low": np.nan, "macro_area_up": np.nan,
	                      "micro_area_mean": np.nan, "micro_area_low": np.nan, "micro_area_up": np.nan},
	              "pr": {"x": np.linspace(0, 1, 101), "y_mean": np.nan, "y_low": np.nan, "y_up": np.nan,
	                     "macro_area_mean": np.nan, "macro_area_low": np.nan, "macro_area_up": np.nan,
	                     "micro_area_mean": np.nan, "micro_area_low": np.nan, "micro_area_up": np.nan},
	              "bootstrap_distributions": {}}
	metrics_csv = {"TaskFolder": task_name_original, "Kappa de Cohen": VALOR_NO_DISPONIBLE,
	               "Exactitud Balanceada": VALOR_NO_DISPONIBLE, "AUC (Macro OvR)": VALOR_NO_DISPONIBLE,
	               "AUC (Micro)": VALOR_NO_DISPONIBLE, "AUPR (Macro)": VALOR_NO_DISPONIBLE,
	               "AUPR (Micro)": VALOR_NO_DISPONIBLE}
	if y_true is None or y_prob is None or y_pred is None or classes_arr is None or num_classes is None or num_classes == 0:
		print(f"  ⚠️ Skipping metrics for '{display_name}' ({task_name_original}) due to load_task_data issues.")
		return metrics_csv, empty_plot
	metrics_csv = {"TaskFolder": task_name_original};
	bootstrap_dists = {}
	fmt = lambda v, l, u: f"{v:.3f} ({l:.3f}-{u:.3f})" if not (
				np.isnan(l) or np.isnan(u)) else f"{v:.3f} (IC {VALOR_NO_DISPONIBLE})" if not np.isnan(
		v) else VALOR_NO_DISPONIBLE

	k, kl, ku, kbs = bootstrap_scalar_metric(y_true, y_pred, cohen_kappa_wrapper, N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                         task_classes_arr=classes_arr)
	metrics_csv["Kappa de Cohen"] = fmt(k, kl, ku);
	bootstrap_dists["kappa"] = kbs
	ba, bal, bau, babs = bootstrap_scalar_metric(y_true, y_pred, balanced_accuracy_wrapper,
	                                             N_BOOTSTRAPS_FOR_SCALAR_METRICS, task_classes_arr=classes_arr)
	metrics_csv["Exactitud Balanceada"] = fmt(ba, bal, bau);
	bootstrap_dists["balanced_accuracy"] = babs
	auc_m, auc_ml, auc_mu, auc_mbs = bootstrap_scalar_metric(y_true, y_prob, auc_macro_ovr_wrapper,
	                                                         N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                                         task_classes_arr=classes_arr)
	metrics_csv["AUC (Macro OvR)"] = fmt(auc_m, auc_ml, auc_mu);
	bootstrap_dists["auc_macro_ovr"] = auc_mbs
	auc_u, auc_ul, auc_uu, auc_ubs = bootstrap_scalar_metric(y_true, y_prob, auc_micro_wrapper,
	                                                         N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                                         task_classes_arr=classes_arr)
	metrics_csv["AUC (Micro)"] = fmt(auc_u, auc_ul, auc_uu);
	bootstrap_dists["auc_micro"] = auc_ubs
	aupr_m, aupr_ml, aupr_mu, aupr_mbs = bootstrap_scalar_metric(y_true, y_prob, aupr_macro_explicit_wrapper,
	                                                             N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                                             task_classes_arr=classes_arr)
	metrics_csv["AUPR (Macro)"] = fmt(aupr_m, aupr_ml, aupr_mu);
	bootstrap_dists["aupr_macro"] = aupr_mbs
	aupr_u, aupr_ul, aupr_uu, aupr_ubs = bootstrap_scalar_metric(y_true, y_prob, aupr_micro_wrapper,
	                                                             N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                                             task_classes_arr=classes_arr)
	metrics_csv["AUPR (Micro)"] = fmt(aupr_u, aupr_ul, aupr_uu);
	bootstrap_dists["aupr_micro"] = aupr_ubs

	base_fpr, mean_tpr, low_tpr, up_tpr, mean_mac_auc, low_mac_auc, up_mac_auc = get_macro_curve_data_with_ci(y_true,
	                                                                                                          y_prob,
	                                                                                                          classes_arr,
	                                                                                                          num_classes,
	                                                                                                          'roc')
	base_rec, mean_prec, low_prec, up_prec, mean_mac_aupr, low_mac_aupr, up_mac_aupr = get_macro_curve_data_with_ci(
		y_true, y_prob, classes_arr, num_classes, 'pr')

	task_plot_data = {"task_name": task_name_original, "valid": True,
	                  "roc": {"x": base_fpr, "y_mean": mean_tpr, "y_low": low_tpr, "y_up": up_tpr,
	                          "macro_area_mean": mean_mac_auc, "macro_area_low": low_mac_auc,
	                          "macro_area_up": up_mac_auc, "micro_area_mean": auc_u, "micro_area_low": auc_ul,
	                          "micro_area_up": auc_uu},
	                  "pr": {"x": base_rec, "y_mean": mean_prec, "y_low": low_prec, "y_up": up_prec,
	                         "macro_area_mean": mean_mac_aupr, "macro_area_low": low_mac_aupr,
	                         "macro_area_up": up_mac_aupr, "micro_area_mean": aupr_u, "micro_area_low": aupr_ul,
	                         "micro_area_up": aupr_uu},
	                  "bootstrap_distributions": bootstrap_dists}
	return metrics_csv, task_plot_data


SPECIFIC_TASK_DIRS_TO_PROCESS = [
	"task_UBC_histo_subtyping_DIP_512_s1", "task_UBC_histo_subtyping_mb_s1", "task_UBC_histo_subtyping_s1",
	"task_UBC_histo_subtyping_StochasticAttentionSB_k_16_s1", "task_UBC_histo_subtyping_StochasticAttentionSB_k_32_s1",
	"task_UBC_histo_subtyping_StochasticAttentionSB_k_4_s1"]
task_dirs_to_iterate = SPECIFIC_TASK_DIRS_TO_PROCESS

try:
	base_plot_colors = plt.cm.get_cmap('tab10').colors
except AttributeError:
	base_plot_colors = [plt.cm.get_cmap('tab10')(i) for i in range(10)]
TASK_COLOR_MAP = {name: base_plot_colors[i % len(base_plot_colors)] for i, name in
                  enumerate(SPECIFIC_TASK_DIRS_TO_PROCESS)}

print(f"ℹ️ Will process {len(task_dirs_to_iterate)} task(s): {task_dirs_to_iterate}")
if not task_dirs_to_iterate: print(f"🛑 No task subdirectories specified.")

all_tasks_csv_data, all_tasks_plot_data = [], []
for task_folder_name in tqdm(task_dirs_to_iterate, desc="Procesando Tareas Especificadas"):
	csv_data, plot_data = process_task(os.path.join(ROOT_RESULTS_DIR, task_folder_name), task_folder_name)
	all_tasks_csv_data.append(csv_data)
	if plot_data and plot_data.get("valid", False): all_tasks_plot_data.append(plot_data)

if all_tasks_csv_data:
	print(f"\n--- 📄 Escribiendo métricas agregadas a CSV: {AGGREGATED_CSV_FILE} ---")
	csv_header = ["CarpetaTarea", "Kappa de Cohen", "Exactitud Balanceada", "AUC (Macro OvR)", "AUC (Micro)",
	              "AUPR (Macro)", "AUPR (Micro)"]
	normalized_csv_data = [{h: row.get(h, VALOR_NO_DISPONIBLE) for h in csv_header} for row in all_tasks_csv_data]
	try:
		with open(AGGREGATED_CSV_FILE, 'w', newline='', encoding='utf-8') as f:
			writer = csv.DictWriter(f, fieldnames=csv_header);
			writer.writeheader();
			writer.writerows(normalized_csv_data)
		print(f"  Métricas agregadas escritas en {AGGREGATED_CSV_FILE}")
	except IOError as e:
		print(f"  ❌ Error escribiendo CSV: {e}")
else:
	print("ℹ️ No hay datos para CSV.")

if all_tasks_plot_data:
	num_tasks_plot = len(all_tasks_plot_data)
	if num_tasks_plot > 0:
		print(f"\n--- 📈 Graficando Curvas ROC y PR Macro Comparativas (con IC Bootstrap) ---")
		# ROC Plot
		plt.figure();
		ncol_leg = 1 if num_tasks_plot <= 3 else (2 if num_tasks_plot <= 8 else 3)
		for task_data in all_tasks_plot_data:
			roc, name, d_name = task_data["roc"], task_data["task_name"], get_display_task_name(task_data["task_name"],
			                                                                                    TASK_NAME_MAPPING)
			color = TASK_COLOR_MAP.get(name, 'gray')
			if isinstance(roc["y_mean"], np.ndarray) and not np.all(np.isnan(roc["y_mean"])):
				am_m, am_l, am_u = roc["macro_area_mean"], roc["macro_area_low"], roc["macro_area_up"]
				au_m, au_l, au_u = roc["micro_area_mean"], roc["micro_area_low"], roc["micro_area_up"]
				lbl_parts = [d_name]
				lbl_parts.append(f"AUC Macro: {am_m:.2f} ({am_l:.2f}-{am_u:.2f})" if not np.isnan(
					am_m) else f"AUC Macro: {VALOR_NO_DISPONIBLE}")
				lbl_parts.append(f"AUC Micro: {au_m:.2f} ({au_l:.2f}-{au_u:.2f})" if not np.isnan(
					au_m) else f"AUC Micro: {VALOR_NO_DISPONIBLE}")
				plt.plot(roc["x"], roc["y_mean"], color=color, lw=1.5, label="\n".join(lbl_parts))
				if isinstance(roc["y_low"], np.ndarray) and isinstance(roc["y_up"], np.ndarray) and not np.all(
						np.isnan(roc["y_low"])) and not np.all(np.isnan(roc["y_up"])):
					plt.fill_between(roc["x"], roc["y_low"], roc["y_up"], color=color, alpha=0.08)
		plt.plot([0, 1], [0, 1], 'k:', lw=1.5, label='Azar');
		plt.xlim([-0.05, 1.05]);
		plt.ylim([-0.05, 1.05])
		plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)');
		plt.ylabel('Tasa de Verdaderos Positivos (Sensibilidad)')
		plt.title('Curvas ROC Macro Comparativas con IC del 95% (Bootstrap)')
		plt.legend(loc="lower right", fontsize='xx-small', frameon=True, framealpha=0.7, ncol=ncol_leg)
		plt.grid(True, linestyle='--', alpha=0.7)
		plt.savefig(os.path.join(COMPARATIVE_PLOTS_DIR, "curvas_roc_macro_comparativas_con_ic.png"), dpi=300,
		            bbox_inches='tight');
		plt.close()
		print(f"  Guardado curvas_roc_macro_comparativas_con_ic.png")
		# PR Plot
		plt.figure()
		for task_data in all_tasks_plot_data:
			pr, name, d_name = task_data["pr"], task_data["task_name"], get_display_task_name(task_data["task_name"],
			                                                                                  TASK_NAME_MAPPING)
			color = TASK_COLOR_MAP.get(name, 'gray')
			if isinstance(pr["y_mean"], np.ndarray) and not np.all(np.isnan(pr["y_mean"])):
				am_m, am_l, am_u = pr["macro_area_mean"], pr["macro_area_low"], pr["macro_area_up"]
				au_m, au_l, au_u = pr["micro_area_mean"], pr["micro_area_low"], pr["micro_area_up"]
				lbl_parts = [d_name]
				lbl_parts.append(f"AUPR Macro: {am_m:.2f} ({am_l:.2f}-{am_u:.2f})" if not np.isnan(
					am_m) else f"AUPR Macro: {VALOR_NO_DISPONIBLE}")
				lbl_parts.append(f"AUPR Micro: {au_m:.2f} ({au_l:.2f}-{au_u:.2f})" if not np.isnan(
					au_m) else f"AUPR Micro: {VALOR_NO_DISPONIBLE}")
				plt.plot(pr["x"], pr["y_mean"], color=color, lw=1.5, label="\n".join(lbl_parts))
				if isinstance(pr["y_low"], np.ndarray) and isinstance(pr["y_up"], np.ndarray) and not np.all(
						np.isnan(pr["y_low"])) and not np.all(np.isnan(pr["y_up"])):
					plt.fill_between(pr["x"], pr["y_low"], pr["y_up"], color=color, alpha=0.08)
		plt.xlim([-0.05, 1.05]);
		plt.ylim([-0.05, 1.05]);
		plt.xlabel('Recall (Sensibilidad)');
		plt.ylabel('Precisión (Valor Predictivo Positivo)')
		plt.title('Curvas PR Macro Comparativas con IC del 95% (Bootstrap)')
		plt.legend(loc="best", fontsize='xx-small', frameon=True, framealpha=0.7, ncol=ncol_leg)
		plt.grid(True, linestyle='--', alpha=0.7)
		plt.savefig(os.path.join(COMPARATIVE_PLOTS_DIR, "curvas_pr_macro_comparativas_con_ic.png"), dpi=300,
		            bbox_inches='tight');
		plt.close()
		print(f"  Guardado curvas_pr_macro_comparativas_con_ic.png")

		# Histograms
		metric_key_hist, metric_name_hist_es = "balanced_accuracy", "Exactitud Balanceada"
		print(f"\n--- 📊 Graficando Histogramas Bootstrap para {metric_name_hist_es} ---")
		tasks_metric_data = [td for td in all_tasks_plot_data if
		                     td.get("bootstrap_distributions", {}).get(metric_key_hist) and len(
			                     [s for s in td["bootstrap_distributions"][metric_key_hist] if not np.isnan(s)]) > 0]
		if not tasks_metric_data:
			print(f"  ℹ️ No hay tareas con datos bootstrap válidos para {metric_name_hist_es}.")
		else:
			n_eff_tasks = len(tasks_metric_data);
			ncols_hist = min(3, n_eff_tasks);
			nrows_hist = (n_eff_tasks + ncols_hist - 1) // ncols_hist
			fig, axes = plt.subplots(nrows=nrows_hist, ncols=ncols_hist, figsize=(6 * ncols_hist, 5 * nrows_hist),
			                         squeeze=False)
			fig.suptitle(f"Distribuciones Bootstrap para {metric_name_hist_es}", fontsize=18,
			             y=0.995 if nrows_hist > 1 else 1.03)
			ax_flat = axes.flatten()
			for i, task_data_hist in enumerate(tasks_metric_data):
				name_hist, d_name_hist = task_data_hist["task_name"], get_display_task_name(task_data_hist["task_name"],
				                                                                            TASK_NAME_MAPPING)
				scores_hist = [s for s in task_data_hist["bootstrap_distributions"][metric_key_hist] if not np.isnan(s)]
				color_hist = TASK_COLOR_MAP.get(name_hist, 'gray')
				ax = ax_flat[i];
				ax.hist(scores_hist, bins='auto', color=color_hist, alpha=0.75, edgecolor='black', density=True)
				m_s, ci_l, ci_u = np.mean(scores_hist), np.percentile(scores_hist, (ALPHA / 2) * 100), np.percentile(
					scores_hist, 100 - (ALPHA / 2) * 100)
				ax.axvline(m_s, color='red', ls='dashed', lw=1.5, label=f'Media: {m_s:.3f}')
				ax.axvline(ci_l, color='dimgray', ls='dotted', lw=1, label=f'LI IC 95%: {ci_l:.3f}')
				ax.axvline(ci_u, color='dimgray', ls='dotted', lw=1, label=f'LS IC 95%: {ci_u:.3f}')
				ax.legend(fontsize='small');
				ax.set_title(d_name_hist, fontsize=12)
				ax.set_xlabel("Puntuación", fontsize=10);
				ax.set_ylabel("Densidad", fontsize=10);
				ax.tick_params(labelsize=9)
			for j in range(n_eff_tasks, nrows_hist * ncols_hist): fig.delaxes(ax_flat[j])
			plt.tight_layout(rect=[0, 0.02, 1, 0.96 if nrows_hist > 1 else 0.92])
			hist_fname = os.path.join(COMPARATIVE_PLOTS_DIR,
			                          f"histogramas_bootstrap_{''.join(c if c.isalnum() else '_' for c in metric_key_hist)}_todas_tareas.png")
			plt.savefig(hist_fname, dpi=300, bbox_inches='tight');
			plt.close(fig)
			print(f"  Guardados histogramas bootstrap para {metric_name_hist_es} en {hist_fname}")
	else:
		print("ℹ️ No hay datos de gráficos válidos para generar gráficos comparativos.")

	# --- Generate Critical Difference Diagram ---
	print(f"\n--- 📊 Generando Diagrama de Diferencia Crítica ---")
	metric_key_for_cdd = "balanced_accuracy"
	metric_name_for_cdd_title_es = "Exactitud Balanceada"
	higher_is_better = True

	tasks_for_cdd_ordered = []
	if all_tasks_plot_data:
		plot_data_dict = {pd_item["task_name"]: pd_item for pd_item in all_tasks_plot_data}
		for task_name_in_spec in SPECIFIC_TASK_DIRS_TO_PROCESS:
			if task_name_in_spec in plot_data_dict:
				task_data_cdd = plot_data_dict[task_name_in_spec]
				bootstrap_dists_cdd = task_data_cdd.get("bootstrap_distributions")
				if bootstrap_dists_cdd and metric_key_for_cdd in bootstrap_dists_cdd:
					scores_for_task_cdd = bootstrap_dists_cdd[metric_key_for_cdd]
					if isinstance(scores_for_task_cdd, (list, np.ndarray)) and len(
							scores_for_task_cdd) == N_BOOTSTRAPS_FOR_SCALAR_METRICS:
						valid_scores_cdd = [s for s in scores_for_task_cdd if not np.isnan(s)]
						if not valid_scores_cdd:
							print(
								f"  ⚠️ Omitiendo '{get_display_task_name(task_name_in_spec, TASK_NAME_MAPPING)}' para CDD: scores bootstrap NaN.")
							continue
						mean_valid = np.mean(valid_scores_cdd)
						processed_scores = [s if not np.isnan(s) else mean_valid for s in scores_for_task_cdd]
						tasks_for_cdd_ordered.append({
							"name": get_display_task_name(task_name_in_spec, TASK_NAME_MAPPING),
							"scores": processed_scores
						})
					else:
						print(
							f"  ℹ️ Tarea '{get_display_task_name(task_name_in_spec, TASK_NAME_MAPPING)}' con datos bootstrap insuficientes/inválidos para CDD.")
				else:
					print(
						f"  ℹ️ Tarea '{get_display_task_name(task_name_in_spec, TASK_NAME_MAPPING)}' sin distribución bootstrap para CDD.")
	else:
		print("ℹ️ No hay datos de gráficos para CDD.")

	cdd_display_task_names = []
	cdd_task_scores_list = []
	if tasks_for_cdd_ordered and len(tasks_for_cdd_ordered) >= 2:
		cdd_display_task_names = [t["name"] for t in tasks_for_cdd_ordered]
		cdd_task_scores_list = [t["scores"] for t in tasks_for_cdd_ordered]
	else:
		if len(tasks_for_cdd_ordered) < 2:
			print(
				f"  ℹ️ Se necesitan >=2 tareas para CDD para '{metric_name_for_cdd_title_es}'. Encontradas {len(tasks_for_cdd_ordered)}.")

	if len(cdd_display_task_names) >= 2:
		scores_matrix = np.array(cdd_task_scores_list).T  # (n_bootstraps, n_tasks)
		scores_matrix_for_ranking = -scores_matrix if higher_is_better else scores_matrix  # Lower rank is better

		avranks_np = None
		ranks_pd_series = None
		sig_matrix_nemenyi = None

		try:
			ranks_per_bootstrap = np.apply_along_axis(rankdata, axis=1, arr=scores_matrix_for_ranking)
			avranks_np = np.mean(ranks_per_bootstrap, axis=0)
			ranks_pd_series = pd.Series(avranks_np, index=cdd_display_task_names)

			# --- MODIFICACIÓN CORREGIDA: Volver a la forma original de llamar a Nemenyi ---
			# df_scores_for_nemenyi espera los scores (o scores transformados para ranking) en formato ancho
			df_scores_for_nemenyi = pd.DataFrame(scores_matrix_for_ranking, columns=cdd_display_task_names)
			sig_matrix_nemenyi = sp.posthoc_nemenyi_friedman(df_scores_for_nemenyi)
		# --- FIN DE MODIFICACIÓN CORREGIDA ---

		except Exception as e_cdd_calc:
			print(f"  ❌ Error calculando rangos o matriz de significancia para Diagrama CD: {e_cdd_calc}")
			import traceback;

			traceback.print_exc()

		if ranks_pd_series is not None and sig_matrix_nemenyi is not None:
			try:
				fig_cdd, ax_cdd = plt.subplots(
					figsize=(max(10, len(cdd_display_task_names) * 0.9), max(6, len(cdd_display_task_names) * 0.3 + 2)),
					dpi=100)
				title_cdd = f"Diagrama de Diferencia Crítica ({metric_name_for_cdd_title_es}, Prueba de Nemenyi)\n(Ranking promedio más bajo indica mejor rendimiento)"
				plot_critical_difference(ranks_pd_series, sig_matrix_nemenyi, ax=ax_cdd)
				ax_cdd.set_title(title_cdd, fontsize=14)
				plt.tight_layout()
				cdd_fname = os.path.join(COMPARATIVE_PLOTS_DIR, f"diagrama_diferencia_critica_{metric_key_for_cdd}.png")
				plt.savefig(cdd_fname, dpi=300, bbox_inches='tight');
				plt.close(fig_cdd)
				print(f"  ✅ Diagrama de Diferencia Crítica guardado para {metric_name_for_cdd_title_es} en {cdd_fname}")
			except Exception as e_cdd_plot:
				print(f"  ❌ Error generando gráfico del Diagrama de Diferencia Crítica: {e_cdd_plot}")
				import traceback;

				traceback.print_exc()
		else:
			print(f"  ℹ️ Omitiendo Diagrama CD por errores/datos faltantes en rangos o matriz de significancia.")
else:
	print("ℹ️ Ninguna tarea procesada con datos válidos para gráficos comparativos (incl. CDD).")

print(f"\n🎉 Procesamiento completado. Los resultados están en '{COMPARATIVE_PLOTS_DIR}'.")