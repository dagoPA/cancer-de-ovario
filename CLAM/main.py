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
from scipy.stats import rankdata  # Though plot_critical_difference can handle ranking internally
from scikit_posthocs.plotting import plot_critical_difference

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
		# Create a dummy task directory
		dummy_task_dir = os.path.join(ROOT_RESULTS_DIR, "task_dummy_HCC_vs_ICC")
		os.makedirs(dummy_task_dir, exist_ok=True)
		# Create a dummy pickle file (this would normally contain your model's output)
		# This is a very simplified structure for demonstration if the original path is missing.
		# In a real scenario, this file would have actual data.
		dummy_data_content = {}
		for i in range(50):  # Create 50 dummy "slides" for more robust bootstrap
			pred_prob = np.random.rand()
			true_label = np.random.randint(0, 2)
			dummy_data_content[f"slide_{i}"] = {
				"prob": np.array([[1 - pred_prob, pred_prob]]),
				"label": true_label,
				"pred": 1 if pred_prob > 0.5 else 0
			}

		with open(os.path.join(dummy_task_dir, "split_0_results.pkl"), "wb") as f_dummy:
			pickle.dump(dummy_data_content, f_dummy)
		# Create a second dummy task for comparison in CDD
		dummy_task_dir_2 = os.path.join(ROOT_RESULTS_DIR, "task_dummy_MIA_vs_AIS")
		os.makedirs(dummy_task_dir_2, exist_ok=True)
		dummy_data_content_2 = {}
		for i in range(50):  # Create 50 dummy "slides"
			pred_prob = np.random.rand() * 0.8  # Make this one slightly worse on average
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

N_BOOTSTRAPS_FOR_SCALAR_METRICS = 100  # Reduced for faster dummy run, set to 1000 or more for real analysis
N_BOOTSTRAPS_FOR_CURVES = 100  # Reduced for faster dummy run, set to 1000 or more for real analysis
ALPHA = 0.05  # For 95% confidence interval

# --- Output Directories ---
COMPARATIVE_PLOTS_DIR = os.path.join(ROOT_RESULTS_DIR, "plots")
os.makedirs(COMPARATIVE_PLOTS_DIR, exist_ok=True)
AGGREGATED_CSV_FILE = os.path.join(COMPARATIVE_PLOTS_DIR,
                                   "all_tasks_summary_metrics_ext_with_ci.csv")

print(f"ℹ️ Root results directory: {ROOT_RESULTS_DIR}")
print(f"ℹ️ Comparative plots will be saved in: {COMPARATIVE_PLOTS_DIR}")
print(f"ℹ️ Aggregated metrics CSV will be saved as: {AGGREGATED_CSV_FILE}")

# Set a nice style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (13, 10)
plt.rcParams['font.size'] = 9
plt.rcParams['figure.dpi'] = 100


# --- Helper Functions ---

def load_task_data(task_path,
                   pkl_files_to_process=None):
	all_labels, all_probs = [], []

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
				for _, data in results.items():  # Assuming dict of dicts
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

		target_n_cols = max(set(valid_prob_shapes), key=valid_prob_shapes.count) if valid_prob_shapes else -1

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

			if p_arr_np.shape[1] == 1 and target_n_cols > 1:
				pass
			elif p_arr_np.shape[1] != target_n_cols and target_n_cols > 1:
				print(
					f"  ❌ Shape mismatch: prob has {p_arr_np.shape[1]} cols, expected {target_n_cols} for task {os.path.basename(task_path)}. Skipping this item.")
				continue
			processed_probs.append(p_arr_np)

		if not processed_probs:
			print(f"  ❌ No probabilities could be processed for task {os.path.basename(task_path)}.")
			return None, None, None, None, None
		y_prob_agg = np.vstack(processed_probs)

	except ValueError as e_stack:
		prob_shapes_str = str([np.array(p).shape for p in all_probs[:5]]) + "..." if all_probs else "[]"
		print(f"  ❌ Error during np.vstack of probabilities for task {os.path.basename(task_path)}: {e_stack}." \
		      f" Processed shapes (first 5): {[p.shape for p in processed_probs[:5]] if processed_probs else '[]'}. Original shapes (first 5): {prob_shapes_str}")
		return None, None, None, None, None

	if y_true_agg.shape[0] != y_prob_agg.shape[0]:
		print(
			f"  ❌ Mismatch between number of labels ({y_true_agg.shape[0]}) and probabilities ({y_prob_agg.shape[0]}) for task {os.path.basename(task_path)}.")
		return None, None, None, None, None

	if y_prob_agg.shape[1] == 1:
		y_pred_agg = (y_prob_agg > 0.5).astype(int).squeeze()
		task_num_classes = 2
		y_prob_temp = np.zeros((y_prob_agg.shape[0], 2))
		y_prob_temp[:, 1] = y_prob_agg[:, 0]
		y_prob_temp[:, 0] = 1 - y_prob_agg[:, 0]
		y_prob_agg = y_prob_temp
	elif y_prob_agg.ndim == 2:
		y_pred_agg = np.argmax(y_prob_agg, axis=1)
		task_num_classes = y_prob_agg.shape[1]
		if task_num_classes == 0:
			print(f"  ❌ task_num_classes is 0 after processing probabilities for task {os.path.basename(task_path)}.")
			return None, None, None, None, None
	else:
		print(f"  ❌ Unexpected y_prob_agg dimensions: {y_prob_agg.ndim} for task {os.path.basename(task_path)}.")
		return None, None, None, None, None

	task_classes_arr = np.arange(task_num_classes)
	unique_true_labels = np.unique(y_true_agg)
	if not np.all(np.isin(unique_true_labels, task_classes_arr)):
		print(
			f"  ⚠️ Warning: Some true labels in task {os.path.basename(task_path)} ({unique_true_labels}) are outside the expected class range ({task_classes_arr}). This might affect metrics.")

	return y_true_agg, y_prob_agg, y_pred_agg, task_classes_arr, task_num_classes


# --- Wrappers for specific metric calculations for bootstrap_scalar_metric ---
def auc_macro_ovr_wrapper(y_true, y_prob, task_classes_arr, **kwargs):  # Added **kwargs to accept unused args
	if task_classes_arr is None or len(task_classes_arr) < 2 or y_prob.shape[1] < 2 or len(np.unique(y_true)) < 2:
		return np.nan
	try:
		return roc_auc_score(y_true, y_prob, average='macro', multi_class='ovr', labels=task_classes_arr)
	except ValueError:
		return np.nan


def aupr_macro_explicit_wrapper(y_true, y_prob, task_classes_arr, **kwargs):  # Added **kwargs
	return aupr_macro_explicit(y_true, y_prob, task_classes_arr)


def auc_micro_wrapper(y_true, y_prob, task_classes_arr, **kwargs):  # Added **kwargs
	if task_classes_arr is None or len(task_classes_arr) == 0: return np.nan
	valid_indices = np.isin(y_true, task_classes_arr)
	valid_y_true = y_true[valid_indices]
	valid_y_prob = y_prob[valid_indices]

	if len(valid_y_true) == 0 or valid_y_prob.shape[0] == 0: return np.nan
	if len(np.unique(valid_y_true)) < 2 and len(task_classes_arr) > 1:
		return np.nan

	try:
		y_true_bin = label_binarize(valid_y_true, classes=task_classes_arr)
		if y_true_bin.shape[1] != valid_y_prob.shape[1]:
			if y_true_bin.shape[1] == 1 and valid_y_prob.shape[1] == 2:
				temp_bin = np.zeros((len(valid_y_true), len(task_classes_arr)))
				for i_cls, cls_val in enumerate(task_classes_arr):
					temp_bin[:, i_cls] = (valid_y_true == cls_val).astype(int)
				y_true_bin = temp_bin
			else:
				return np.nan

		if y_true_bin.size == 0 or valid_y_prob.size == 0: return np.nan
		if np.sum(y_true_bin) == 0: return np.nan
		if len(np.unique(y_true_bin.ravel())) < 2: return np.nan

		return roc_auc_score(y_true_bin.ravel(), valid_y_prob.ravel())
	except ValueError:
		return np.nan


def aupr_micro_wrapper(y_true, y_prob, task_classes_arr, **kwargs):  # Added **kwargs
	if task_classes_arr is None or len(task_classes_arr) == 0: return np.nan
	valid_indices = np.isin(y_true, task_classes_arr)
	valid_y_true = y_true[valid_indices]
	valid_y_prob = y_prob[valid_indices]

	if len(valid_y_true) == 0 or valid_y_prob.shape[0] == 0: return np.nan

	try:
		y_true_bin = label_binarize(valid_y_true, classes=task_classes_arr)
		if y_true_bin.shape[1] != valid_y_prob.shape[1]:
			if y_true_bin.shape[1] == 1 and valid_y_prob.shape[1] == 2:
				temp_bin = np.zeros((len(valid_y_true), len(task_classes_arr)))
				for i_cls, cls_val in enumerate(task_classes_arr):
					temp_bin[:, i_cls] = (valid_y_true == cls_val).astype(int)
				y_true_bin = temp_bin
			else:
				return np.nan

		if y_true_bin.size == 0 or valid_y_prob.size == 0: return np.nan
		if np.sum(y_true_bin.ravel()) == 0: return np.nan

		return average_precision_score(y_true_bin.ravel(), valid_y_prob.ravel())
	except ValueError:
		return np.nan


# --- Wrapper for cohen_kappa_score for bootstrap_scalar_metric ---
def cohen_kappa_wrapper(y_true, y_pred, task_classes_arr, **kwargs):
	# If task_classes_arr is None or has <2 unique values in y_true, labels might not be needed or useful
	# sklearn's cohen_kappa_score handles this by itself, but can specify labels if desired for consistency
	# However, if y_true in a bootstrap sample contains only one class, kappa is often 0 or undefined.
	# sklearn usually returns 0.0 in such cases if preds are also all that one class, or NaN if it can't compute.
	unique_labels_in_sample = np.unique(y_true)
	if len(unique_labels_in_sample) < 2 and (task_classes_arr is not None and len(task_classes_arr) > 1):
		# Conventionally, Kappa is 0 or undefined if only one true class is present in the sample.
		# Let sklearn handle it, it often returns 0.0. If it raises ValueError, bootstrap will catch.
		pass
	try:
		# Pass task_classes_arr as labels if it's meaningful (multiclass context)
		# For binary, or if sample reduced to single class, `labels` param might not be strictly needed
		# or could even cause issues if not all `task_classes_arr` are in `y_true` and `y_pred`.
		# Let's be cautious: only pass labels if the sample still appears multi-class.
		if task_classes_arr is not None and len(task_classes_arr) > 1 and len(unique_labels_in_sample) > 1:
			return cohen_kappa_score(y_true, y_pred, labels=task_classes_arr)
		else:
			return cohen_kappa_score(y_true, y_pred)  # Let sklearn infer labels or handle single-class case
	except ValueError:
		return np.nan


# --- Wrapper for balanced_accuracy_score for bootstrap_scalar_metric ---
def balanced_accuracy_wrapper(y_true, y_pred, task_classes_arr, **kwargs):  # task_classes_arr not used by BA by default
	# Balanced accuracy can be computed even if a class is missing in y_true in a sample (it gives 0 for that class's recall).
	# Sklearn handles this.
	try:
		return balanced_accuracy_score(y_true, y_pred)
	except ValueError:  # Should not happen if y_true/y_pred are non-empty
		return np.nan


def bootstrap_scalar_metric(y_true, y_pred_or_prob, metric_func_wrapper, n_bootstraps,
                            task_classes_arr=None,  # is_prob is implicitly handled by metric_func_wrapper
                            **metric_kwargs_for_original_call):  # Pass other kwargs to original call
	n_samples = len(y_true)
	if n_samples == 0:
		return np.nan, np.nan, np.nan, []

	bootstrapped_scores = []
	original_score = np.nan

	# Ensure task_classes_arr is passed to the metric_func_wrapper if it's defined.
	# The wrapper itself will decide if/how to use it.
	kwargs_for_metric = {'task_classes_arr': task_classes_arr}
	kwargs_for_metric.update(metric_kwargs_for_original_call)

	try:
		original_score = metric_func_wrapper(y_true, y_pred_or_prob, **kwargs_for_metric)
	except Exception:
		original_score = np.nan  # Or log error

	for _ in range(n_bootstraps):
		indices = np.random.choice(n_samples, n_samples, replace=True)
		y_true_sample = y_true[indices]

		if y_pred_or_prob.ndim == 1:
			y_data_sample = y_pred_or_prob[indices]
		elif y_pred_or_prob.ndim == 2:
			y_data_sample = y_pred_or_prob[indices, :]
		else:
			bootstrapped_scores.append(np.nan)
			continue

		if len(y_true_sample) == 0:
			bootstrapped_scores.append(np.nan)
			continue

		# Update task_classes_arr for the sample if needed, or pass the original
		# For most metrics, the original task_classes_arr (full set of classes) is appropriate
		kwargs_for_metric_sample = {'task_classes_arr': task_classes_arr}  # Use original task_classes_arr
		kwargs_for_metric_sample.update(metric_kwargs_for_original_call)

		try:
			score = metric_func_wrapper(y_true_sample, y_data_sample, **kwargs_for_metric_sample)
			bootstrapped_scores.append(score)
		except Exception:  # Catch any error from metric calculation
			bootstrapped_scores.append(np.nan)

	valid_scores = [s for s in bootstrapped_scores if not np.isnan(s)]
	if not valid_scores:
		return original_score, np.nan, np.nan, bootstrapped_scores  # return original list even if all nan

	lower_bound = np.percentile(valid_scores, (ALPHA / 2) * 100)
	upper_bound = np.percentile(valid_scores, (1 - ALPHA / 2) * 100)
	return original_score, lower_bound, upper_bound, bootstrapped_scores  # return all scores


def aupr_macro_explicit(y_true, y_prob, task_classes_arr):
	if task_classes_arr is None or len(task_classes_arr) < 2 or y_prob.shape[1] != len(task_classes_arr):
		return np.nan

	valid_indices = np.isin(y_true, task_classes_arr)
	y_true_filtered = y_true[valid_indices]
	y_prob_filtered = y_prob[valid_indices]

	if len(y_true_filtered) == 0:
		return np.nan

	try:
		y_true_bin = label_binarize(y_true_filtered, classes=task_classes_arr)
		if y_true_bin.shape[1] != len(task_classes_arr):
			temp_bin = np.zeros((len(y_true_filtered), len(task_classes_arr)))
			unique_labels_in_sample = np.unique(y_true_filtered)
			for i, cls_val in enumerate(task_classes_arr):
				if cls_val in unique_labels_in_sample:
					temp_bin[:, i] = (y_true_filtered == cls_val).astype(int)
			y_true_bin = temp_bin

		if y_true_bin.shape[1] != y_prob_filtered.shape[1]:
			return np.nan

	except ValueError:
		return np.nan

	ap_scores = []
	for i in range(len(task_classes_arr)):
		y_t_class = y_true_bin[:, i]
		y_p_class = y_prob_filtered[:, i]

		if np.sum(y_t_class) == 0:
			ap_scores.append(np.nan)
		elif len(np.unique(y_t_class)) < 2:
			if np.all(y_t_class == 1):
				ap_scores.append(1.0)
			else:
				ap_scores.append(np.nan)
		else:
			try:
				ap_scores.append(average_precision_score(y_t_class, y_p_class))
			except ValueError:
				ap_scores.append(np.nan)

	valid_ap = [s for s in ap_scores if not np.isnan(s)]
	return np.mean(valid_ap) if valid_ap else np.nan


def get_macro_curve_data_with_ci(y_true_task, y_prob_task, task_classes_arr, task_num_classes, curve_type='roc'):
	base_points = np.linspace(0, 1, 101)
	task_bootstrap_macro_curves = []
	task_bootstrap_macro_areas = []

	if task_num_classes == 0 or task_classes_arr is None or len(task_classes_arr) == 0:
		return base_points, *(np.full_like(base_points, np.nan),) * 3, *(np.nan,) * 3

	for _ in tqdm(range(N_BOOTSTRAPS_FOR_CURVES), desc=f"Bootstrapping Macro {curve_type.upper()} curves", leave=False,
	              ncols=80):
		indices = np.random.choice(len(y_true_task), len(y_true_task), replace=True)
		y_true_sample = y_true_task[indices]
		y_prob_sample = y_prob_task[indices, :]

		sample_mask = np.isin(y_true_sample, task_classes_arr)
		y_true_sample_filt = y_true_sample[sample_mask]
		y_prob_sample_filt = y_prob_sample[sample_mask]

		if len(y_true_sample_filt) == 0:
			task_bootstrap_macro_curves.append(np.full_like(base_points, np.nan))
			task_bootstrap_macro_areas.append(np.nan)
			continue

		try:
			y_true_bin_sample = label_binarize(y_true_sample_filt, classes=task_classes_arr)
			if y_true_bin_sample.shape[1] < task_num_classes:
				temp_bin = np.zeros((len(y_true_sample_filt), task_num_classes))
				for i_cls_task, cls_task_val in enumerate(task_classes_arr):
					temp_bin[:, i_cls_task] = (y_true_sample_filt == cls_task_val).astype(int)
				y_true_bin_sample = temp_bin
			if y_true_bin_sample.shape[1] != task_num_classes:
				task_bootstrap_macro_curves.append(np.full_like(base_points, np.nan))
				task_bootstrap_macro_areas.append(np.nan)
				continue
		except ValueError:
			task_bootstrap_macro_curves.append(np.full_like(base_points, np.nan))
			task_bootstrap_macro_areas.append(np.nan)
			continue

		current_bootstrap_per_class_curves = []
		current_bootstrap_per_class_areas = []

		for i in range(task_num_classes):
			y_t_c_sample = y_true_bin_sample[:, i]
			y_p_c_sample = y_prob_sample_filt[:, i]
			metric1_v, metric2_v, area_v = np.nan, np.nan, np.nan
			interp_m2 = np.full_like(base_points, np.nan)

			if len(np.unique(y_t_c_sample)) < 2:
				if curve_type == 'pr' and np.sum(y_t_c_sample) > 0 and np.all(y_t_c_sample == 1):
					area_v = 1.0
					interp_m2 = np.ones_like(base_points)
			else:
				if curve_type == 'roc':
					try:
						m1, m2, _ = roc_curve(y_t_c_sample, y_p_c_sample)
						if len(m1) > 1 and len(m2) > 1: area_v = auc(m1, m2); metric1_v, metric2_v = m1, m2
					except ValueError:
						pass
				elif curve_type == 'pr':
					if np.sum(y_t_c_sample) > 0:
						try:
							m2_pr, m1_pr, _ = precision_recall_curve(y_t_c_sample, y_p_c_sample)
							if len(m1_pr) > 0 and len(m2_pr) > 0: area_v = average_precision_score(y_t_c_sample,
							                                                                       y_p_c_sample); metric1_v, metric2_v = m1_pr, m2_pr
						except ValueError:
							pass

			if isinstance(metric1_v, np.ndarray) and isinstance(metric2_v, np.ndarray) and len(metric1_v) > 1:
				sort_idx = np.argsort(metric1_v)
				sorted_m1 = metric1_v[sort_idx];
				sorted_m2 = metric2_v[sort_idx]
				unique_m1, unique_idx = np.unique(sorted_m1, return_index=True)
				interp_m2 = np.interp(base_points, unique_m1, sorted_m2[unique_idx])
				if curve_type == 'roc': interp_m2[0] = 0.0; interp_m2[-1] = 1.0

			current_bootstrap_per_class_curves.append(interp_m2)
			current_bootstrap_per_class_areas.append(area_v)

		valid_curves = [c for c in current_bootstrap_per_class_curves if not np.all(np.isnan(c))]
		task_bootstrap_macro_curves.append(
			np.nanmean(np.array(valid_curves), axis=0) if valid_curves else np.full_like(base_points, np.nan))
		valid_areas = [a for a in current_bootstrap_per_class_areas if not np.isnan(a)]
		task_bootstrap_macro_areas.append(np.nanmean(valid_areas) if valid_areas else np.nan)

	if not task_bootstrap_macro_curves:
		return base_points, *(np.full_like(base_points, np.nan),) * 3, *(np.nan,) * 3

	valid_bootstrap_curves_for_ci = [c for c in task_bootstrap_macro_curves if not np.all(np.isnan(c))]
	valid_bootstrap_areas_for_ci = [a for a in task_bootstrap_macro_areas if not np.isnan(a)]

	mean_c_pts, low_c_pts, up_c_pts = (np.full_like(base_points, np.nan),) * 3
	if valid_bootstrap_curves_for_ci:
		stacked_mc = np.array(valid_bootstrap_curves_for_ci)
		mean_c_pts = np.nanmean(stacked_mc, axis=0)
		low_c_pts = np.nanpercentile(stacked_mc, (ALPHA / 2) * 100, axis=0)
		up_c_pts = np.nanpercentile(stacked_mc, 100 - (ALPHA / 2) * 100, axis=0)

	mean_a, low_a, up_a = (np.nan,) * 3
	if valid_bootstrap_areas_for_ci:
		valid_ma_np = np.array(valid_bootstrap_areas_for_ci)
		mean_a = np.nanmean(valid_ma_np)
		low_a = np.nanpercentile(valid_ma_np, (ALPHA / 2) * 100)
		up_a = np.nanpercentile(valid_ma_np, 100 - (ALPHA / 2) * 100)

	return base_points, mean_c_pts, low_c_pts, up_c_pts, mean_a, low_a, up_a


def process_task(task_path, task_name):
	y_true_task, y_prob_task, y_pred_task, task_classes_arr, task_num_classes = load_task_data(task_path)

	empty_plot_data = {
		"task_name": task_name, "valid": False,
		"roc": {"x": np.linspace(0, 1, 101), "y_mean": np.nan, "y_low": np.nan, "y_up": np.nan,
		        "macro_area_mean": np.nan, "macro_area_low": np.nan, "macro_area_up": np.nan,
		        "micro_area_mean": np.nan, "micro_area_low": np.nan, "micro_area_up": np.nan},
		"pr": {"x": np.linspace(0, 1, 101), "y_mean": np.nan, "y_low": np.nan, "y_up": np.nan,
		       "macro_area_mean": np.nan, "macro_area_low": np.nan, "macro_area_up": np.nan,
		       "micro_area_mean": np.nan, "micro_area_low": np.nan, "micro_area_up": np.nan},
		"bootstrap_distributions": {}
	}
	metrics_for_csv = {"TaskFolder": task_name, "Cohen's Kappa": "N/A", "Balanced Accuracy": "N/A",
	                   "AUC (Macro OvR)": "N/A", "AUC (Micro)": "N/A", "AUPR (Macro)": "N/A", "AUPR (Micro)": "N/A"}

	if y_true_task is None or y_prob_task is None or y_pred_task is None or \
			task_classes_arr is None or task_num_classes is None or task_num_classes == 0:
		print(f"  ⚠️ Skipping task {task_name} due to missing data from load_task_data.")
		return metrics_for_csv, empty_plot_data

	metrics_for_csv = {"TaskFolder": task_name}
	bootstrap_dists = {}

	def format_metric_for_csv(val, low, up):
		if np.isnan(val): return "N/A"
		return f"{val:.3f} ({low:.3f}-{up:.3f})" if not (np.isnan(low) or np.isnan(up)) else f"{val:.3f} (CI N/A)"

	kappa, kl, ku, kappa_bs = bootstrap_scalar_metric(y_true_task, y_pred_task,
	                                                  cohen_kappa_wrapper,
	                                                  N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                                  task_classes_arr=task_classes_arr)
	metrics_for_csv["Cohen's Kappa"] = format_metric_for_csv(kappa, kl, ku)
	bootstrap_dists["kappa"] = kappa_bs

	ba, bal, bau, ba_bs = bootstrap_scalar_metric(y_true_task, y_pred_task,
	                                              balanced_accuracy_wrapper,
	                                              N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                              task_classes_arr=task_classes_arr)  # task_classes_arr passed for consistency
	metrics_for_csv["Balanced Accuracy"] = format_metric_for_csv(ba, bal, bau)
	bootstrap_dists["balanced_accuracy"] = ba_bs

	auc_m, auc_ml, auc_mu, auc_m_bs = bootstrap_scalar_metric(y_true_task, y_prob_task, auc_macro_ovr_wrapper,
	                                                          N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                                          task_classes_arr=task_classes_arr)
	metrics_for_csv["AUC (Macro OvR)"] = format_metric_for_csv(auc_m, auc_ml, auc_mu)
	bootstrap_dists["auc_macro_ovr"] = auc_m_bs

	auc_micro, auc_microl, auc_microu, auc_micro_bs = bootstrap_scalar_metric(y_true_task, y_prob_task,
	                                                                          auc_micro_wrapper,
	                                                                          N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                                                          task_classes_arr=task_classes_arr)
	metrics_for_csv["AUC (Micro)"] = format_metric_for_csv(auc_micro, auc_microl, auc_microu)
	bootstrap_dists["auc_micro"] = auc_micro_bs

	aupr_m, aupr_ml, aupr_mu, aupr_m_bs = bootstrap_scalar_metric(y_true_task, y_prob_task, aupr_macro_explicit_wrapper,
	                                                              N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                                              task_classes_arr=task_classes_arr)
	metrics_for_csv["AUPR (Macro)"] = format_metric_for_csv(aupr_m, aupr_ml, aupr_mu)
	bootstrap_dists["aupr_macro"] = aupr_m_bs

	aupr_micro, aupr_microl, aupr_microu, aupr_micro_bs = bootstrap_scalar_metric(y_true_task, y_prob_task,
	                                                                              aupr_micro_wrapper,
	                                                                              N_BOOTSTRAPS_FOR_SCALAR_METRICS,
	                                                                              task_classes_arr=task_classes_arr)
	metrics_for_csv["AUPR (Micro)"] = format_metric_for_csv(aupr_micro, aupr_microl, aupr_microu)
	bootstrap_dists["aupr_micro"] = aupr_micro_bs

	base_fpr, mean_tpr, low_tpr, up_tpr, mean_macro_auc, low_macro_auc, up_macro_auc = get_macro_curve_data_with_ci(
		y_true_task, y_prob_task, task_classes_arr, task_num_classes, curve_type='roc')
	base_rec, mean_prec, low_prec, up_prec, mean_macro_aupr, low_macro_aupr, up_macro_aupr = get_macro_curve_data_with_ci(
		y_true_task, y_prob_task, task_classes_arr, task_num_classes, curve_type='pr')

	task_plot_data = {
		"task_name": task_name, "valid": True,
		"roc": {"x": base_fpr, "y_mean": mean_tpr, "y_low": low_tpr, "y_up": up_tpr, "macro_area_mean": mean_macro_auc,
		        "macro_area_low": low_macro_auc, "macro_area_up": up_macro_auc, "micro_area_mean": auc_micro,
		        "micro_area_low": auc_microl, "micro_area_up": auc_microu},
		"pr": {"x": base_rec, "y_mean": mean_prec, "y_low": low_prec, "y_up": up_prec,
		       "macro_area_mean": mean_macro_aupr, "macro_area_low": low_macro_aupr, "macro_area_up": up_macro_aupr,
		       "micro_area_mean": aupr_micro, "micro_area_low": aupr_microl, "micro_area_up": aupr_microu},
		"bootstrap_distributions": bootstrap_dists
	}
	return metrics_for_csv, task_plot_data


# --- Main Processing Loop ---
all_tasks_csv_data = []
all_tasks_plot_data = []

task_dirs = sorted(
	[d for d in os.listdir(ROOT_RESULTS_DIR) if os.path.isdir(os.path.join(ROOT_RESULTS_DIR, d)) and d != "plots"])
if not task_dirs:
	print(
		f"🛑 No task subdirectories found in {ROOT_RESULTS_DIR}. Ensure ROOT_RESULTS_DIR is set correctly and contains task subfolders.")
else:
	print(f"Found {len(task_dirs)} potential tasks: {task_dirs}")

for task_name in tqdm(task_dirs, desc="Processing Tasks"):
	task_data_path = os.path.join(ROOT_RESULTS_DIR, task_name)
	csv_data, plot_data = process_task(task_data_path, task_name)
	if csv_data: all_tasks_csv_data.append(csv_data)
	if plot_data and plot_data.get("valid", False): all_tasks_plot_data.append(plot_data)

# --- Generate Aggregated CSV ---
if all_tasks_csv_data:
	print(f"\n--- 📄 Writing aggregated metrics to CSV: {AGGREGATED_CSV_FILE} ---")
	csv_header = ["TaskFolder", "Cohen's Kappa", "Balanced Accuracy", "AUC (Macro OvR)", "AUC (Micro)", "AUPR (Macro)",
	              "AUPR (Micro)"]
	try:
		with open(AGGREGATED_CSV_FILE, 'w', newline='') as csvfile:
			writer = csv.DictWriter(csvfile, fieldnames=csv_header)
			writer.writeheader()
			writer.writerows(all_tasks_csv_data)
		print(f"  Successfully wrote aggregated metrics to {AGGREGATED_CSV_FILE}")
	except IOError as e:
		print(f"  ❌ Error writing aggregated CSV file: {e}")
else:
	print("ℹ️ No data to write to aggregated CSV (all_tasks_csv_data is empty).")

# --- Generate Comparative Plots (Bootstrap CIs are plotted here) ---
if all_tasks_plot_data:
	num_tasks_with_plot_data = len(all_tasks_plot_data)
	if num_tasks_with_plot_data > 0:
		print(f"\n--- 📈 Plotting Comparative Macro ROC & PR Curves (with Bootstrap CIs) ---")
		try:
			base_colors = plt.cm.get_cmap('tab10').colors
		except AttributeError:
			base_colors = plt.cm.get_cmap('viridis',
			                              num_tasks_with_plot_data).colors if num_tasks_with_plot_data > 0 else []
		if not base_colors and num_tasks_with_plot_data > 0:
			base_colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
		colors_to_use = [base_colors[i % len(base_colors)] for i in range(num_tasks_with_plot_data)]

		# Comparative ROC Plot
		plt.figure(figsize=(13, 10))
		for i, task_data in enumerate(all_tasks_plot_data):
			roc = task_data["roc"]
			task_name_short = task_data["task_name"].replace("task_UBC_histo_subtyping_", "").replace("task_", "")
			if isinstance(roc["y_mean"], np.ndarray) and not np.all(np.isnan(roc["y_mean"])):
				area_m_m, area_m_l, area_m_u = roc["macro_area_mean"], roc["macro_area_low"], roc["macro_area_up"]
				area_u_m, area_u_l, area_u_u = roc["micro_area_mean"], roc["micro_area_low"], roc["micro_area_up"]
				label_str = f"{task_name_short}\n" \
				            f"Macro AUC: {area_m_m:.2f} ({area_m_l:.2f}-{area_m_u:.2f})\n" if not np.isnan(
					area_m_m) else f"{task_name_short}\nMacro AUC: N/A\n"
				label_str += f"Micro AUC: {area_u_m:.2f} ({area_u_l:.2f}-{area_u_u:.2f})" if not np.isnan(
					area_u_m) else "Micro AUC: N/A"
				plt.plot(roc["x"], roc["y_mean"], color=colors_to_use[i], lw=1.5, label=label_str)
				if isinstance(roc["y_low"], np.ndarray) and isinstance(roc["y_up"], np.ndarray) and \
						not np.all(np.isnan(roc["y_low"])) and not np.all(np.isnan(roc["y_up"])):
					plt.fill_between(roc["x"], roc["y_low"], roc["y_up"], color=colors_to_use[i], alpha=0.08)
		plt.plot([0, 1], [0, 1], 'k:', lw=1.5, label='Chance')
		plt.xlim([-0.05, 1.05]);
		plt.ylim([-0.05, 1.05])
		plt.xlabel('False Positive Rate (1 - Specificity)');
		plt.ylabel('True Positive Rate (Sensitivity)')
		plt.title('Comparative Macro ROC Curves with 95% CI (Bootstrap)')
		ncol_legend = 1 if num_tasks_with_plot_data <= 3 else (2 if num_tasks_with_plot_data <= 8 else 3)
		plt.legend(loc="lower right", fontsize='xx-small', frameon=True, framealpha=0.7, ncol=ncol_legend)
		plt.grid(True, linestyle='--', alpha=0.7)
		plt.savefig(os.path.join(COMPARATIVE_PLOTS_DIR, "comparative_macro_roc_curves_with_ci.png"), dpi=300,
		            bbox_inches='tight')
		plt.close()
		print(f"  Saved comparative_macro_roc_curves_with_ci.png")

		# Comparative PR Plot
		plt.figure(figsize=(13, 10))
		for i, task_data in enumerate(all_tasks_plot_data):
			pr = task_data["pr"]
			task_name_short = task_data["task_name"].replace("task_UBC_histo_subtyping_", "").replace("task_", "")
			if isinstance(pr["y_mean"], np.ndarray) and not np.all(np.isnan(pr["y_mean"])):
				area_m_m, area_m_l, area_m_u = pr["macro_area_mean"], pr["macro_area_low"], pr["macro_area_up"]
				area_u_m, area_u_l, area_u_u = pr["micro_area_mean"], pr["micro_area_low"], pr["micro_area_up"]
				label_str = f"{task_name_short}\n" \
				            f"Macro AUPR: {area_m_m:.2f} ({area_m_l:.2f}-{area_m_u:.2f})\n" if not np.isnan(
					area_m_m) else f"{task_name_short}\nMacro AUPR: N/A\n"
				label_str += f"Micro AUPR: {area_u_m:.2f} ({area_u_l:.2f}-{area_u_u:.2f})" if not np.isnan(
					area_u_m) else "Micro AUPR: N/A"
				plt.plot(pr["x"], pr["y_mean"], color=colors_to_use[i], lw=1.5, label=label_str)
				if isinstance(pr["y_low"], np.ndarray) and isinstance(pr["y_up"], np.ndarray) and \
						not np.all(np.isnan(pr["y_low"])) and not np.all(np.isnan(pr["y_up"])):
					plt.fill_between(pr["x"], pr["y_low"], pr["y_up"], color=colors_to_use[i], alpha=0.08)
		plt.xlim([-0.05, 1.05]);
		plt.ylim([-0.05, 1.05])
		plt.xlabel('Recall (Sensitivity)');
		plt.ylabel('Precision (Positive Predictive Value)')
		plt.title('Comparative Macro PR Curves with 95% CI (Bootstrap)')
		plt.legend(loc="best", fontsize='xx-small', frameon=True, framealpha=0.7, ncol=ncol_legend)
		plt.grid(True, linestyle='--', alpha=0.7)
		plt.savefig(os.path.join(COMPARATIVE_PLOTS_DIR, "comparative_macro_pr_curves_with_ci.png"), dpi=300,
		            bbox_inches='tight')
		plt.close()
		print(f"  Saved comparative_macro_pr_curves_with_ci.png")

		# --- Plot Bootstrap Histograms for Balanced Accuracy (All Tasks) ---
		print(f"\n--- 📊 Plotting Bootstrap Score Histograms for Balanced Accuracy (All Tasks) ---")
		metric_key_to_plot = "balanced_accuracy";
		metric_name_for_title = "Balanced Accuracy"
		if num_tasks_with_plot_data > 0:
			tasks_with_metric_data = []
			for task_data in all_tasks_plot_data:
				bootstrap_dists = task_data.get("bootstrap_distributions")
				if bootstrap_dists and bootstrap_dists.get(metric_key_to_plot) and len(
						bootstrap_dists.get(metric_key_to_plot)) > 0:
					tasks_with_metric_data.append(task_data)
			if not tasks_with_metric_data:
				print(f"  ℹ️ No tasks found with valid bootstrap data for {metric_name_for_title}.")
			else:
				num_effective_tasks = len(tasks_with_metric_data);
				ncols = 3;
				nrows = (num_effective_tasks + ncols - 1) // ncols
				fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(6 * ncols, 5 * nrows), squeeze=False)
				fig.suptitle(f"Bootstrap Score Distributions for {metric_name_for_title} (All Tasks)", fontsize=18,
				             y=0.99 if nrows > 1 else 1.02)
				ax_flat = axes.flatten()
				for i, task_data in enumerate(tasks_with_metric_data):
					task_name = task_data["task_name"];
					task_name_short = task_name.replace("task_UBC_histo_subtyping_", "").replace("task_", "")
					bootstrap_dists = task_data.get("bootstrap_distributions");
					original_task_index = -1
					for original_idx, original_task_d in enumerate(all_tasks_plot_data):
						if original_task_d["task_name"] == task_name: original_task_index = original_idx; break
					task_color = colors_to_use[
						original_task_index] if original_task_index != -1 and original_task_index < len(
						colors_to_use) else 'gray'
					ax = ax_flat[i];
					scores = bootstrap_dists.get(metric_key_to_plot)
					ax.hist(scores, bins='auto', color=task_color, alpha=0.75, edgecolor='black', density=True)
					mean_score = np.mean([s for s in scores if not np.isnan(s)])  # Calculate mean from non-NaN scores
					ci_low = np.percentile([s for s in scores if not np.isnan(s)], (ALPHA / 2) * 100)
					ci_up = np.percentile([s for s in scores if not np.isnan(s)], 100 - (ALPHA / 2) * 100)
					ax.axvline(mean_score, color='red', linestyle='dashed', linewidth=1.5,
					           label=f'Mean: {mean_score:.3f}')
					ax.axvline(ci_low, color='dimgray', linestyle='dotted', linewidth=1.5,
					           label=f'CI Low: {ci_low:.3f}')
					ax.axvline(ci_up, color='dimgray', linestyle='dotted', linewidth=1.5, label=f'CI Up: {ci_up:.3f}')
					ax.legend(fontsize='small');
					ax.set_title(task_name_short, fontsize=12)
					ax.set_xlabel("Score", fontsize=10);
					ax.set_ylabel("Density", fontsize=10)
					ax.tick_params(axis='both', which='major', labelsize=9)
				for j in range(num_effective_tasks, nrows * ncols): fig.delaxes(ax_flat[j])
				plt.tight_layout(rect=[0, 0.02, 1, 0.95 if nrows > 1 and num_effective_tasks > 0 else 0.92])
				safe_metric_key = "".join(c if c.isalnum() else "_" for c in metric_key_to_plot)
				hist_plot_filename = os.path.join(COMPARATIVE_PLOTS_DIR,
				                                  f"bootstrap_histograms_{safe_metric_key}_all_tasks.png")
				plt.savefig(hist_plot_filename, dpi=300, bbox_inches='tight');
				plt.close(fig)
				print(f"  Saved combined bootstrap histograms for {metric_name_for_title} to {hist_plot_filename}")
	else:
		print("ℹ️ No valid plot data from any task to generate comparative plots (including histograms).")

	# --- Generate Critical Difference Diagram ---
	print(f"\n--- 📊 Generating Critical Difference Diagram ---")
	# Choose the metric for CDD. Key should match one in 'bootstrap_distributions'
	metric_key_for_cdd = "balanced_accuracy"
	metric_name_for_cdd_title = "Balanced Accuracy"
	higher_is_better = True  # For Balanced Accuracy, higher scores are better

	cdd_task_names = []
	cdd_task_scores_list = []

	for task_data in all_tasks_plot_data:
		if task_data.get("valid", False):
			bootstrap_dists = task_data.get("bootstrap_distributions")
			if bootstrap_dists:
				scores = bootstrap_dists.get(metric_key_for_cdd)
				# Ensure scores is a list/array and contains non-NaN values
				if scores and isinstance(scores, (list, np.ndarray)) and \
						len(scores) == N_BOOTSTRAPS_FOR_SCALAR_METRICS and \
						not all(np.isnan(s) for s in scores):  # Check if not all are NaN

					# Replace any NaNs with mean of non-NaNs for that task's bootstrap, or skip task if too many NaNs
					valid_s_for_task = [s for s in scores if not np.isnan(s)]
					if not valid_s_for_task:  # All scores were NaN for this task's bootstrap
						print(
							f"  ⚠️ Skipping task {task_data['task_name']} for CDD due to all NaN bootstrap scores for {metric_key_for_cdd}.")
						continue

					mean_valid_score = np.mean(valid_s_for_task)
					processed_scores = [s if not np.isnan(s) else mean_valid_score for s in scores]

					cdd_task_names.append(
						task_data["task_name"].replace("task_UBC_histo_subtyping_", "").replace("task_", ""))
					cdd_task_scores_list.append(processed_scores)
				else:
					print(
						f"  ℹ️ Task {task_data['task_name']} has no valid bootstrap data for {metric_key_for_cdd} for CDD.")
			else:
				print(f"  ℹ️ Task {task_data['task_name']} has no bootstrap_distributions for CDD.")
		else:
			print(f"  ℹ️ Task {task_data['task_name']} is not valid, skipping for CDD.")

	if len(cdd_task_names) < 2:
		print(
			f"  ℹ️ Need at least two tasks with valid data to generate a Critical Difference Diagram. Found {len(cdd_task_names)}.")
	else:
		# Prepare data for scikit-posthocs: numpy array where columns are tasks, rows are bootstrap samples
		# plot_critical_difference expects (n_datasets, n_classifiers)
		scores_matrix = np.array(cdd_task_scores_list).T  # Transpose to (bootstrap_samples, tasks)

		# If higher scores are better for the metric, negate them because plot_critical_difference assumes lower scores are better for ranking
		if higher_is_better:
			scores_matrix_for_plot = -scores_matrix
		else:
			scores_matrix_for_plot = scores_matrix

		try:
			fig, ax = plt.subplots(
				figsize=(max(8, len(cdd_task_names) * 0.8), 5 + len(cdd_task_names) * 0.2))  # Adjust size

			# The plot_critical_difference function handles ranking and Nemenyi test internally
			# It expects data where lower values indicate better performance.
			plot_critical_difference(scores_matrix_for_plot, labels=cdd_task_names, ax=ax,
			                         alpha_level=ALPHA)  # Pass alpha_level

			ax.set_title(f"Critical Difference Diagram ({metric_name_for_cdd_title}, Nemenyi test, α={ALPHA})",
			             fontsize=14)
			plt.tight_layout()
			cdd_plot_filename = os.path.join(COMPARATIVE_PLOTS_DIR,
			                                 f"critical_difference_diagram_{metric_key_for_cdd}.png")
			plt.savefig(cdd_plot_filename, dpi=300, bbox_inches='tight')
			plt.close(fig)
			print(f"  ✅ Saved Critical Difference Diagram for {metric_name_for_cdd_title} to {cdd_plot_filename}")

		except Exception as e:
			print(f"  ❌ Error generating Critical Difference Diagram: {e}")
			import traceback

			traceback.print_exc()

else:
	print("ℹ️ No tasks processed successfully or yielded valid plot data, skipping plot generation (including CDD).")

print(f"\n🎉 Processing complete. Outputs are in '{COMPARATIVE_PLOTS_DIR}'.")