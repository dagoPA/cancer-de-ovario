import queue
import threading

import numpy as np
import pandas as pd
import torch
import torch.nn as nn  # Ensure nn is imported for CrossEntropyLoss etc.

from ..utils.utils import *  # Assuming this imports print_network, get_optim, get_split_loader, calculate_error
import os
from ..datasets.dataset_generic import save_splits
from CLAM.models.model_mil import MIL_fc, MIL_fc_mc
# Updated import to include CLAM_DIP_SB and CLAM_StochasticAttention_SB
from CLAM.models.model_clam import CLAM_MB, CLAM_SB, CLAM_SB_PLIP_FEATURES, CLAM_DIP_SB, CLAM_StochasticAttention_SB
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.metrics import auc as calc_auc
from matplotlib import pyplot as plt


class Accuracy_Logger(object):
	"""Accuracy logger"""

	def __init__(self, n_classes):
		super(Accuracy_Logger, self).__init__()
		self.n_classes = n_classes
		self.initialize()

	def initialize(self):
		self.data = [{"count": 0, "correct": 0} for i in range(self.n_classes)]

	def log(self, Y_hat, Y):
		Y_hat = int(Y_hat)
		Y = int(Y)
		self.data[Y]["count"] += 1
		self.data[Y]["correct"] += (Y_hat == Y)

	def log_batch(self, Y_hat, Y):
		Y_hat = np.array(Y_hat).astype(int)
		Y = np.array(Y).astype(int)
		for label_class in np.unique(Y):
			cls_mask = Y == label_class
			self.data[label_class]["count"] += cls_mask.sum()
			self.data[label_class]["correct"] += (Y_hat[cls_mask] == Y[cls_mask]).sum()

	def get_summary(self, c):
		count = self.data[c]["count"]
		correct = self.data[c]["correct"]

		if count == 0:
			acc = None
		else:
			acc = float(correct) / count

		return acc, correct, count


class EarlyStopping:
	"""Early stops the training if validation loss doesn't improve after a given patience."""

	def __init__(self, patience=20, stop_epoch=50, verbose=False):
		"""
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 20
            stop_epoch (int): Earliest epoch possible for stopping
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
        """
		self.patience = patience
		self.stop_epoch = stop_epoch
		self.verbose = verbose
		self.counter = 0
		self.best_score = None
		self.early_stop = False
		self.val_loss_min = np.Inf

	def __call__(self, epoch, val_loss, model, ckpt_name='checkpoint.pt'):

		score = -val_loss

		if self.best_score is None:
			self.best_score = score
			self.save_checkpoint(val_loss, model, ckpt_name)
		elif score < self.best_score:
			self.counter += 1
			print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
			if self.counter >= self.patience and epoch > self.stop_epoch:
				self.early_stop = True
		else:
			self.best_score = score
			self.save_checkpoint(val_loss, model, ckpt_name)
			self.counter = 0

	def save_checkpoint(self, val_loss, model, ckpt_name):
		'''Saves model when validation loss decrease.'''
		if self.verbose:
			print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
		torch.save(model.state_dict(), ckpt_name)
		self.val_loss_min = val_loss


def train(datasets, cur, args):
	"""
        train for a single fold
    """
	print('\nTraining Fold {}!'.format(cur))
	writer_dir = os.path.join(args.results_dir, str(cur))
	if not os.path.isdir(writer_dir):
		os.mkdir(writer_dir)

	if args.log_data:
		from tensorboardX import SummaryWriter
		writer = SummaryWriter(writer_dir, flush_secs=15)
	else:
		writer = None

	print('\nInit train/val/test splits...', end=' ')
	train_split, val_split, test_split = datasets
	save_splits(datasets, ['train', 'val', 'test'], os.path.join(args.results_dir, 'splits_{}.csv'.format(cur)))
	print('Done!')
	print("Training on {} samples".format(len(train_split)))
	print("Validating on {} samples".format(len(val_split)))
	print("Testing on {} samples".format(len(test_split)))

	print('\nInit loss function...', end=' ')
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	if args.bag_loss == 'svm':
		from topk.svm import SmoothTop1SVM
		loss_fn = SmoothTop1SVM(n_classes=args.n_classes)
		if device.type == 'cuda':
			loss_fn = loss_fn.cuda()
	else:
		loss_fn = nn.CrossEntropyLoss()
	print('Done!')

	print('\nInit Model...', end=' ')
	model_dict = {"dropout": args.drop_out, 'n_classes': args.n_classes}

	# Common instance_loss_fn definition for CLAM models
	if args.inst_loss == 'svm':
		from topk.svm import SmoothTop1SVM
		instance_loss_fn = SmoothTop1SVM(n_classes=2)
		if device.type == 'cuda':
			instance_loss_fn = instance_loss_fn.cuda()
	elif args.inst_loss == 'ce':
		instance_loss_fn = nn.CrossEntropyLoss()
	else:
		instance_loss_fn = None

	# Model instantiation logic
	if args.model_type == 'clam_dip_sb':
		model_dict.update({
			'original_feature_dim': args.original_feature_dim,
			'dip_k': args.dip_k,
			'dip_hidden_dim': args.dip_hidden_dim,
			'gate': True,
			'size_arg': args.model_size,
			'k_sample': args.B,  # k_sample for instance classifier
			'instance_loss_fn': instance_loss_fn,
			'subtyping': args.subtyping
		})
		model = CLAM_DIP_SB(**model_dict)
	elif args.model_type == 'clam_stochastic_attention_sb':  # New model type
		model_dict.update({
			'original_feature_dim': args.original_feature_dim,
			'attention_sample_k': args.attention_sample_k,  # New hyperparameter
			'gate': True,  # Default for SB variants, can be an arg if needed for this too
			'size_arg': args.model_size,
			'k_sample': args.B,  # k_sample for instance classifier
			'instance_loss_fn': instance_loss_fn,
			'subtyping': args.subtyping
		})
		model = CLAM_StochasticAttention_SB(**model_dict)
	elif args.model_type in ['clam_sb', 'clam_mb', 'clam_sb_plip_features']:
		# CLAM_SB and PLIP_FEATURES expect input dim 512 by default from their size_dict
		# If original_feature_dim is not 512, these models might need adjustment or ensure features are projected
		# For now, assume features are 512 for these, or model_size handles it.
		# For CLAM_SB/MB, original_feature_dim is effectively handled by their internal size_dict[size_arg][0]
		# if we assume CONCH (512) is used when model_size="small" and its size_dict[0] is 512.
		# The new models (DIP, Stochastic) explicitly take original_feature_dim.
		if args.model_type != 'clam_mb':  # CLAM_MB uses n_classes in attention, CLAM_SB uses 1.
			# All SB variants (CLAM_SB, CLAM_SB_PLIP_FEATURES) will use original_feature_dim if model's __init__ is updated
			# For now, CLAM_SB and CLAM_SB_PLIP_FEATURES don't explicitly take original_feature_dim in constructor.
			# They rely on their internal size_dict. Let's assume this is intended for them.
			pass

		if args.model_size is not None:
			model_dict.update({"size_arg": args.model_size})
		if args.subtyping:
			model_dict.update({'subtyping': True})
		if args.B > 0:
			model_dict.update({'k_sample': args.B})

		model_dict.update({'instance_loss_fn': instance_loss_fn})

		if args.model_type == 'clam_sb':
			# Pass original_feature_dim if CLAM_SB is modified to accept it, otherwise it uses its internal default (512 for "small")
			# model_dict['original_feature_dim'] = args.original_feature_dim # If CLAM_SB is updated
			model = CLAM_SB(**model_dict)
		elif args.model_type == 'clam_sb_plip_features':
			# model_dict['original_feature_dim'] = args.original_feature_dim # If CLAM_SB_PLIP is updated
			model = CLAM_SB_PLIP_FEATURES(**model_dict)
		elif args.model_type == 'clam_mb':
			# model_dict['original_feature_dim'] = args.original_feature_dim # If CLAM_MB is updated
			model = CLAM_MB(**model_dict)

	elif args.model_type == 'mil':
		if args.n_classes > 2:
			model = MIL_fc_mc(**model_dict)
		else:
			model = MIL_fc(**model_dict)
	else:
		raise NotImplementedError

	if hasattr(model, 'relocate'):
		model.relocate()
	else:
		model = model.to(device)

	# Pretrained model loading: Be cautious with new model types if architecture changed significantly
	if args.pretrained_model is not None and args.model_type in ['clam_sb', 'clam_mb', 'clam_sb_plip_features',
	                                                             'clam_dip_sb', 'clam_stochastic_attention_sb']:
		try:
			# Use strict=False if parts of the model are new (e.g., DIP module, or if attention_sample_k implies new params)
			# CLAM_StochasticAttention_SB is structurally similar to CLAM_SB, so strict=True might work if loading CLAM_SB weights
			# but if any new layers/params not in the pretrain, strict=False is safer.
			strict_load = True
			if args.model_type in ['clam_dip_sb', 'clam_stochastic_attention_sb']:  # New models might have differences
				strict_load = False
			model.load_state_dict(torch.load(args.pretrained_model), strict=strict_load)
			print(f"Loaded pretrained model from {args.pretrained_model} with strict={strict_load}")
		except Exception as e:
			print(f"Could not load pretrained model: {e}. Training from scratch.")

	print('Done!')
	print_network(model)

	print('\nInit optimizer ...', end=' ')
	optimizer = get_optim(model, args)
	print('Done!')

	print('\nInit Loaders...', end=' ')
	train_loader = get_split_loader(train_split, training=True, testing=args.testing, weighted=args.weighted_sample)
	val_loader = get_split_loader(val_split, testing=args.testing)
	test_loader = get_split_loader(test_split, testing=args.testing)
	print('Done!')

	print('\nSetup EarlyStopping...', end=' ')
	if args.early_stopping:
		early_stopping = EarlyStopping(patience=20, stop_epoch=50, verbose=True)
	else:
		early_stopping = None
	print('Done!')

	for epoch in range(args.max_epochs):
		# Check if model type requires CLAM-specific loop (with instance loss)
		# Added 'clam_stochastic_attention_sb' to this list
		if args.model_type in ['clam_sb', 'clam_mb', 'clam_sb_plip_features', 'clam_dip_sb',
		                       'clam_stochastic_attention_sb'] and not args.no_inst_cluster:
			train_loop_clam(epoch, model, train_loader, optimizer, args.n_classes, args.bag_weight, writer, loss_fn,
			                device)

			stop = validate_clam(cur, epoch, model, val_loader, args.n_classes,
			                     early_stopping, writer, loss_fn, args.results_dir, device)
		else:  # MIL model or CLAM with instance clustering disabled
			train_loop(epoch, model, train_loader, optimizer, args.n_classes, writer, loss_fn, device)
			stop = validate(cur, epoch, model, val_loader, args.n_classes,
			                early_stopping, writer, loss_fn, args.results_dir, device)

		if stop:
			break

	if args.early_stopping and early_stopping.best_score is not None:
		model.load_state_dict(torch.load(os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))))
	else:
		torch.save(model.state_dict(), os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur)))

	_, val_error, val_auc, _ = summary(model, val_loader, args.n_classes, device)
	print('Val error: {:.4f}, ROC AUC: {:.4f}'.format(val_error, val_auc))

	results_dict, test_error, test_auc, acc_logger = summary(model, test_loader, args.n_classes, device)
	print('Test error: {:.4f}, ROC AUC: {:.4f}'.format(test_error, test_auc))

	for i in range(args.n_classes):
		acc, correct, count = acc_logger.get_summary(i)
		print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
		if writer and acc is not None:
			writer.add_scalar('final/test_class_{}_acc'.format(i), acc, 0)

	if writer:
		writer.add_scalar('final/val_error', val_error, 0)
		writer.add_scalar('final/val_auc', val_auc, 0)
		writer.add_scalar('final/test_error', test_error, 0)
		writer.add_scalar('final/test_auc', test_auc, 0)
		writer.close()
	return results_dict, test_auc, val_auc, 1 - test_error, 1 - val_error


def train_loop_clam(epoch, model, loader, optimizer, n_classes, bag_weight, writer=None, loss_fn=None, device=None):
	model.train()
	acc_logger = Accuracy_Logger(n_classes=n_classes)
	inst_logger = Accuracy_Logger(n_classes=2)

	train_loss = 0.
	train_error = 0.
	train_inst_loss = 0.
	inst_count = 0

	print('\n')
	for batch_idx, (data, label) in enumerate(loader):
		data, label = data.to(device), label.to(device)

		if not isinstance(label, torch.Tensor):
			label = torch.tensor(label, device=device)
		if label.dim() == 0:
			label = label.unsqueeze(0)

		logits, Y_prob, Y_hat, _, instance_dict = model(data, label=label, instance_eval=True)

		acc_logger.log(Y_hat.item(), label.item())
		loss = loss_fn(logits, label)
		loss_value = loss.item()

		instance_loss = instance_dict.get('instance_loss', torch.tensor(0.0, device=device))

		if instance_loss.item() != 0.0 and not instance_loss.requires_grad and model.instance_loss_fn is not None:
			pass

		if model.instance_loss_fn is not None:
			inst_count += 1
			instance_loss_value = instance_loss.item()
			train_inst_loss += instance_loss_value
			total_loss = bag_weight * loss + (1 - bag_weight) * instance_loss

			inst_preds = instance_dict.get('inst_preds')
			inst_labels = instance_dict.get('inst_labels')
			if inst_preds is not None and inst_labels is not None and len(inst_preds) > 0:
				inst_logger.log_batch(inst_preds, inst_labels)
		else:
			total_loss = loss
			instance_loss_value = 0.0

		train_loss += loss_value
		if (batch_idx + 1) % 20 == 0:
			print('batch {}, loss: {:.4f}, instance_loss: {:.4f}, weighted_loss: {:.4f}, '.format(batch_idx, loss_value,
			                                                                                      instance_loss_value,
			                                                                                      total_loss.item()) +
			      'label: {}, bag_size: {}'.format(label.item(), data.size(0)))

		error = calculate_error(Y_hat, label)
		train_error += error

		total_loss.backward()
		optimizer.step()
		optimizer.zero_grad()

	train_loss /= len(loader)
	train_error /= len(loader)

	if inst_count > 0:
		train_inst_loss /= inst_count
		print('\nInstance Level Classification:')
		for i in range(2):
			acc, correct, count = inst_logger.get_summary(i)
			print('class {} clustering acc {}: correct {}/{}'.format(i, acc, correct, count))

	print('Epoch: {}, train_loss: {:.4f}, train_clustering_loss:  {:.4f}, train_error: {:.4f}'.format(epoch, train_loss,
	                                                                                                  train_inst_loss if inst_count > 0 else 0.0,
	                                                                                                  train_error))
	print('Slide Level Classification:')
	for i in range(n_classes):
		acc, correct, count = acc_logger.get_summary(i)
		print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
		if writer and acc is not None:
			writer.add_scalar('train/class_{}_acc'.format(i), acc, epoch)

	if writer:
		writer.add_scalar('train/loss', train_loss, epoch)
		writer.add_scalar('train/error', train_error, epoch)
		if inst_count > 0:
			writer.add_scalar('train/clustering_loss', train_inst_loss, epoch)




def train_loop(epoch, model, loader, optimizer, n_classes, writer=None, loss_fn=None, device=None):
	model.train()
	acc_logger = Accuracy_Logger(n_classes=n_classes)
	train_loss = 0.
	train_error = 0.

	print('\n')
	for batch_idx, (data, label) in enumerate(loader):
		data, label = data.to(device), label.to(device)
		if not isinstance(label, torch.Tensor):
			label = torch.tensor(label, device=device)
		if label.dim() == 0:
			label = label.unsqueeze(0)

		logits, Y_prob, Y_hat, _, _ = model(data)

		acc_logger.log(Y_hat.item(), label.item())
		loss = loss_fn(logits, label)
		loss_value = loss.item()

		train_loss += loss_value
		if (batch_idx + 1) % 20 == 0:
			print('batch {}, loss: {:.4f}, label: {}, bag_size: {}'.format(batch_idx, loss_value, label.item(),
			                                                               data.size(0)))

		error = calculate_error(Y_hat, label)
		train_error += error

		loss.backward()
		optimizer.step()
		optimizer.zero_grad()

	train_loss /= len(loader)
	train_error /= len(loader)

	print('Epoch: {}, train_loss: {:.4f}, train_error: {:.4f}'.format(epoch, train_loss, train_error))
	print('Slide Level Classification:')
	for i in range(n_classes):
		acc, correct, count = acc_logger.get_summary(i)
		print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
		if writer and acc is not None:
			writer.add_scalar('train/class_{}_acc'.format(i), acc, epoch)

	if writer:
		writer.add_scalar('train/loss', train_loss, epoch)
		writer.add_scalar('train/error', train_error, epoch)


def validate(cur, epoch, model, loader, n_classes, early_stopping=None, writer=None, loss_fn=None, results_dir=None,
             device=None):
	model.eval()
	acc_logger = Accuracy_Logger(n_classes=n_classes)
	val_loss = 0.
	val_error = 0.

	prob = np.zeros((len(loader), n_classes))
	labels = np.zeros(len(loader))

	with torch.no_grad():
		for batch_idx, (data, label) in enumerate(loader):
			data, label = data.to(device, non_blocking=True), label.to(device, non_blocking=True)
			if not isinstance(label, torch.Tensor):
				label = torch.tensor(label, device=device)
			if label.dim() == 0:
				label = label.unsqueeze(0)

			logits, Y_prob, Y_hat, _, _ = model(data)

			acc_logger.log(Y_hat.item(), label.item())
			loss = loss_fn(logits, label)
			prob[batch_idx] = Y_prob.cpu().numpy()
			labels[batch_idx] = label.item()

			val_loss += loss.item()
			error = calculate_error(Y_hat, label)
			val_error += error

	val_error /= len(loader)
	val_loss /= len(loader)

	if n_classes == 2:
		auc = roc_auc_score(labels, prob[:, 1])
	else:  # OvR for multi-class
		binary_labels = label_binarize(labels, classes=[i for i in range(n_classes)])
		if np.sum(
				binary_labels) == 0:  # All labels are of a class not in 0..n_classes-1 (should not happen with proper data)
			auc = float('nan')
			print("Warning: No valid labels found for AUC calculation in validation (multi-class).")
		else:
			# Check if all labels are the same - roc_auc_score might error or give misleading result
			if len(np.unique(labels)) == 1 and n_classes > 1:
				auc = float('nan')  # Or 0.5, depending on convention for single-class presence
				print(f"Warning: Only one class present in validation labels: {np.unique(labels)}. AUC is nan.")
			else:
				try:
					auc = roc_auc_score(labels, prob, multi_class='ovr')
				except ValueError as e:
					print(f"ValueError during multi-class AUC calculation in validation: {e}. AUC set to nan.")
					auc = float('nan')

	if writer:
		writer.add_scalar('val/loss', val_loss, epoch)
		writer.add_scalar('val/auc', auc, epoch)
		writer.add_scalar('val/error', val_error, epoch)

	print('\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}'.format(val_loss, val_error, auc))
	print('Slide Level Classification:')
	for i in range(n_classes):
		acc, correct, count = acc_logger.get_summary(i)
		print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
		if writer and acc is not None:
			writer.add_scalar('val/class_{}_acc'.format(i), acc, epoch)

	if early_stopping:
		assert results_dir
		early_stopping(epoch, val_loss, model, ckpt_name=os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)))
		if early_stopping.early_stop:
			print("Early stopping")
			return True
	return False


def validate_clam(cur, epoch, model, loader, n_classes, early_stopping=None, writer=None, loss_fn=None,
                  results_dir=None, device=None):
	model.eval()
	acc_logger = Accuracy_Logger(n_classes=n_classes)
	inst_logger = Accuracy_Logger(n_classes=2)
	val_loss = 0.
	val_error = 0.
	val_inst_loss = 0.
	inst_count = 0

	prob = np.zeros((len(loader), n_classes))
	labels = np.zeros(len(loader))

	with torch.no_grad():
		for batch_idx, (data, label) in enumerate(loader):
			data, label = data.to(device), label.to(device)
			if not isinstance(label, torch.Tensor):
				label = torch.tensor(label, device=device)
			if label.dim() == 0:
				label = label.unsqueeze(0)

			logits, Y_prob, Y_hat, _, instance_dict = model(data, label=label, instance_eval=True)
			acc_logger.log(Y_hat.item(), label.item())

			loss = loss_fn(logits, label)
			val_loss += loss.item()

			# Ensure instance_loss_fn exists on model before trying to use instance_dict
			# model.instance_loss_fn is checked in train loop, but good practice here too.
			# The instance_dict will contain 'instance_loss' if instance_eval=True and model calculates it.
			current_instance_loss = instance_dict.get('instance_loss')  # Can be None or a tensor
			if current_instance_loss is not None:
				if isinstance(current_instance_loss, torch.Tensor):
					val_inst_loss += current_instance_loss.item()
					inst_count += 1
				# else: could be 0.0 from older models if no loss, or if k_sample was 0

				inst_preds = instance_dict.get('inst_preds')
				inst_labels = instance_dict.get('inst_labels')
				if inst_preds is not None and inst_labels is not None and len(inst_preds) > 0:
					inst_logger.log_batch(inst_preds, inst_labels)

			prob[batch_idx] = Y_prob.cpu().numpy()
			labels[batch_idx] = label.item()
			error = calculate_error(Y_hat, label)
			val_error += error

	val_error /= len(loader)
	val_loss /= len(loader)
	if inst_count > 0:
		val_inst_loss /= inst_count

	if n_classes == 2:
		if len(np.unique(labels)) < 2:  # Check if only one class present
			auc = float('nan')
			print(
				f"Warning: Only one class present in validation labels: {np.unique(labels)}. AUC for binary case is nan.")
		else:
			auc = roc_auc_score(labels, prob[:, 1])
	else:  # OvR for multi-class
		binary_labels = label_binarize(labels, classes=[i for i in range(n_classes)])
		# Ensure classes used for binarization are actually present or cover the range
		# classes_present = np.unique(labels).astype(int)
		# actual_classes_for_binarize = [c for c in range(n_classes) if c in classes_present]

		aucs = []
		valid_classes_for_auc = 0
		for class_idx in range(n_classes):
			# Check if class has positive samples and negative samples after binarization
			if len(np.unique(binary_labels[:, class_idx])) < 2:  # Only one value (all 0s or all 1s for this class)
				aucs.append(float('nan'))
			# print(f"Warning: Class {class_idx} has only one type of label in validation. AUC for this class is nan.")
			else:
				fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], prob[:, class_idx])
				aucs.append(calc_auc(fpr, tpr))
				valid_classes_for_auc += 1

		if valid_classes_for_auc > 0:
			auc = np.nanmean(np.array(aucs))  # nanmean ignores nans
		else:  # All classes had issues
			auc = float('nan')
			print(
				"Warning: No valid classes for multi-class AUC calculation in validation. All class-specific AUCs were nan.")

	print('\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}'.format(val_loss, val_error, auc))
	if inst_count > 0:  # only print if instance loss was calculated
		print('Instance Level Classification val_inst_loss: {:.4f}'.format(val_inst_loss))
		for i in range(2):
			acc, correct, count = inst_logger.get_summary(i)
			if count > 0:  # Only print if there are instances for this class
				print('class {} clustering acc {}: correct {}/{}'.format(i, acc, correct, count))

	if writer:
		writer.add_scalar('val/loss', val_loss, epoch)
		writer.add_scalar('val/auc', auc, epoch)
		writer.add_scalar('val/error', val_error, epoch)
		if inst_count > 0:
			writer.add_scalar('val/inst_loss', val_inst_loss, epoch)

	print('Slide Level Classification:')
	for i in range(n_classes):
		acc, correct, count = acc_logger.get_summary(i)
		print('class {}: acc {}, correct {}/{}'.format(i, acc, correct, count))
		if writer and acc is not None:
			writer.add_scalar('val/class_{}_acc'.format(i), acc, epoch)

	if early_stopping:
		assert results_dir
		early_stopping(epoch, val_loss, model, ckpt_name=os.path.join(results_dir, "s_{}_checkpoint.pt".format(cur)))
		if early_stopping.early_stop:
			print("Early stopping")
			return True
	return False


def summary(model, loader, n_classes, device=None):
	acc_logger = Accuracy_Logger(n_classes=n_classes)
	model.eval()
	test_error = 0.

	all_probs = np.zeros((len(loader), n_classes))
	all_labels = np.zeros(len(loader))

	# Assuming loader.dataset.slide_data and its 'slide_id' column exists.
	# Handle cases where it might not (e.g. if a different dataset type is used)
	slide_ids = None
	if hasattr(loader.dataset, 'slide_data') and isinstance(loader.dataset.slide_data,
	                                                        pd.DataFrame) and 'slide_id' in loader.dataset.slide_data.columns:
		slide_ids = loader.dataset.slide_data['slide_id']
	elif hasattr(loader.dataset, 'slide_data') and isinstance(loader.dataset.slide_data, list) and len(
			loader.dataset.slide_data) > 0 and isinstance(loader.dataset.slide_data[0],
	                                                      str):  # if slide_data is a list of slide_ids
		slide_ids = pd.Series(loader.dataset.slide_data)  # Convert to series for .iloc
	else:
		print("Warning: slide_ids not found in loader.dataset.slide_data. Patient results will use batch index.")
		slide_ids = pd.Series(range(len(loader.dataset)))  # Fallback to indices

	patient_results = {}

	for batch_idx, (data, label) in enumerate(loader):
		data, label = data.to(device), label.to(device)

		# Get slide_id for this batch
		# slide_id = slide_ids.iloc[batch_idx] # This assumes loader batch_size is 1 and shuffle is False or consistent
		# A more robust way if loader shuffles or batch_size > 1 (though MIL usually batch_size=1 for bags):
		# Need to get slide_id from the dataset item itself if possible, or pass index from dataloader
		# For now, assuming loader gives single bags in order of dataset.
		# If loader.dataset is a Subset, indices might be different.
		# The original code had slide_ids.iloc[batch_idx], implies loader is not shuffling test/val.
		current_slide_id = slide_ids.iloc[loader.sampler.first_index + batch_idx] if hasattr(loader.sampler,
		                                                                                     'first_index') else \
		slide_ids.iloc[batch_idx]

		if not isinstance(label, torch.Tensor):
			label = torch.tensor(label, device=device)
		if label.dim() == 0:
			label = label.unsqueeze(0)

		with torch.no_grad():
			# For CLAM models, instance_eval can be False for summary.
			# Label might not be needed by model.forward if instance_eval=False and model doesn't require it otherwise.
			# For all CLAM models, if instance_eval=False, label is optional for forward pass.
			if isinstance(model, (CLAM_SB, CLAM_MB, CLAM_SB_PLIP_FEATURES, CLAM_DIP_SB, CLAM_StochasticAttention_SB)):
				logits, Y_prob, Y_hat, _, _ = model(data, label=label,
				                                    instance_eval=False)  # Pass label for safety, though not always used
			else:  # MIL
				logits, Y_prob, Y_hat, _, _ = model(data)

		acc_logger.log(Y_hat.item(), label.item())
		probs = Y_prob.cpu().numpy()
		all_probs[batch_idx] = probs
		all_labels[batch_idx] = label.item()

		patient_results.update({str(current_slide_id): {'slide_id': np.array(str(current_slide_id)), 'prob': probs,
		                                                'label': label.item()}})
		error = calculate_error(Y_hat, label)
		test_error += error

	test_error /= len(loader)

	if n_classes == 2:
		if len(np.unique(all_labels)) < 2:
			auc = float('nan')
			print(
				f"Warning: Only one class present in test/summary labels: {np.unique(all_labels)}. AUC for binary case is nan.")
		else:
			auc = roc_auc_score(all_labels, all_probs[:, 1])
	else:  # OvR for multi-class
		binary_labels = label_binarize(all_labels, classes=[i for i in range(n_classes)])
		aucs = []
		valid_classes_for_auc = 0
		for class_idx in range(n_classes):
			if len(np.unique(binary_labels[:, class_idx])) < 2:
				aucs.append(float('nan'))
			else:
				fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
				aucs.append(calc_auc(fpr, tpr))
				valid_classes_for_auc += 1
		if valid_classes_for_auc > 0:
			auc = np.nanmean(np.array(aucs))
		else:
			auc = float('nan')
			print(
				"Warning: No valid classes for multi-class AUC calculation in summary. All class-specific AUCs were nan.")

	return patient_results, test_error, auc, acc_logger
