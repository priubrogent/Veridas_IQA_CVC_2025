
import torch
import torch.nn as nn

class MultiTaskLoss(nn.Module):
    """
    Multi-task classification loss that ignores missing labels (marked as 0).
    It expects predictions and targets as dictionaries mapping task names to tensors.
    """
    def __init__(self, task_weights=None):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss(reduction='none', ignore_index=-1)
        self.task_weights = task_weights if task_weights else {}

    def forward(self, predictions: dict, targets: dict):
        total_loss = 0.0
        individual_losses = {}

        # FIX: Iterate over the tasks present in the ground-truth targets,
        # not the model's predictions. This prevents a KeyError when the model
        # outputs a prediction for a task not being trained in the current setup.
        for task, task_targets in targets.items():
            # Ensure the model actually produced an output for this task
            if task not in predictions or predictions[task] is None:
                continue
            
            preds = predictions[task]
            
            shifted_targets = torch.where(
                task_targets == 0,
                torch.tensor(-1, device=task_targets.device, dtype=torch.long),
                task_targets - 1
            ).long()

            loss_per_sample = self.loss_fn(preds, shifted_targets)
            mask = (shifted_targets != -1).float()
            task_loss = (loss_per_sample * mask).sum() / mask.sum().clamp(min=1)

            weight = self.task_weights.get(task, 1.0)
            total_loss += weight * task_loss
            individual_losses[task] = task_loss.detach()

        return total_loss, individual_losses

class MultiTaskRegressionLoss(nn.Module):
    """
    Multi-task regression loss (MSE) that ignores missing labels (marked as 0).
    """
    def __init__(self, task_weights=None):
        super().__init__()
        self.loss_fn = nn.MSELoss(reduction='none')
        self.task_weights = task_weights if task_weights else {}

    def forward(self, predictions: dict, targets: dict):
        total_loss = 0.0
        individual_losses = {}

        # FIX: Iterate over the tasks present in the ground-truth targets.
        # This aligns the loss calculation with the tasks specified in the dataloader
        # and avoids KeyErrors for tasks the model might predict but for which
        # no labels are provided.
        for task, task_targets in targets.items():
            # Ensure the model actually produced an output for this task
            if task not in predictions or predictions[task] is None:
                continue

            preds = predictions[task]
            task_targets = task_targets.float()
            
            preds = preds.squeeze()

            mask = (task_targets != 0).float()
            
            loss_per_sample = self.loss_fn(preds, task_targets)
            task_loss = (loss_per_sample * mask).sum() / mask.sum().clamp(min=1)

            weight = self.task_weights.get(task, 1.0)
            total_loss += weight * task_loss
            
            individual_losses[task] = task_loss.detach()

        return total_loss, individual_losses