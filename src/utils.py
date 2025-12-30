import torch
import torch.nn as nn
import numpy as np
import pandas as pd

class PinballLoss(nn.Module):
    """
    Calculates the quantile interpretation likelihood (Pinball Loss).
    aggregated over multiple quantiles.
    """
    def __init__(self, quantiles=[0.1, 0.5, 0.9], width_weight=0.0):
        super().__init__()
        self.quantiles = quantiles
        self.width_weight = width_weight

    def forward(self, preds, target):
        """
        preds: (Batch, N_Quantiles)
        target: (Batch, 1) or (Batch) -> Realized Value
        """
        if target.dim() == 1:
            target = target.unsqueeze(1)
            
        losses = []
        for i, q in enumerate(self.quantiles):
            error = target - preds[:, i:i+1]
            loss = torch.max(q * error, (q - 1) * error)
            losses.append(loss)
            
        # Sum over quantiles, Mean over batch
        quantile_loss = torch.sum(torch.stack(losses, dim=1), dim=1).mean()
        
        # Width Penalty (High - Low)
        # Assumes quantiles are sorted. Last - First.
        if self.width_weight > 0:
            width = (preds[:, -1] - preds[:, 0]).mean()
            return quantile_loss + self.width_weight * width
            
        return quantile_loss



class ConformalCalibrator:
    """
    Implements Conformalized Quantile Regression (CQR).
    """
    def __init__(self, alpha=0.1):
        """
        alpha: Miscoverage rate (e.g. 0.1 for 90% coverage)
        """
        self.alpha = alpha
        self.q_correction = 0.0

    def calibrate(self, preds_low, preds_high, targets):
        """
        Compute conformity scores on calibration set and find Correction Q.
        preds_low: (N,)
        preds_high: (N,)
        targets: (N,)
        """
        # Score = max(y_low - y, y - y_high)
        # If y is inside, score is negative.
        # If y is outside, score is positive.
        
        scores = np.maximum(preds_low - targets, targets - preds_high)
        
        # Calculate (1-alpha) quantile of scores
        # We want to cover (1-alpha) of the calibration set
        q = np.quantile(scores, 1 - self.alpha, method='higher')
        
        self.q_correction = q
        self.q_hat = q
        print(f"Calibrated Q Adjustment: {self.q_correction:.4f}")
        return self.q_correction

    def predict(self, preds_low, preds_high):
        """
        Apply correction.
        """
        # Expand interval by Q
        lower = preds_low - self.q_correction
        upper = preds_high + self.q_correction
        return lower, upper

class AdaptiveConformalInference:
    """
    Adaptive Conformal Inference (ACI).
    Updates alpha_t based on recent coverage error to handle distribution shifts.
    Ref: Gibbs & Candes (2021)
    """
    def __init__(self, target_alpha=0.1, lr=0.05):
        self.target_alpha = target_alpha
        self.current_alpha = target_alpha
        self.lr = lr # Gamma step size

    def update(self, y_true, y_lower, y_upper):
        """
        Update alpha based on whether y_true was covered.
        """
        is_covered = (y_true >= y_lower) and (y_true <= y_upper)
        err = 0 if is_covered else 1
        
        # If err (1) > target (0.1), we are under-covering.
        # We need to decrease alpha? No.
        # Let's think:
        # We essentially want to track the quantile of scores. ACI usually updates the target quantile directly or the score threshold.
        # Simple ACI: Update alpha_t.
        # alpha_{t+1} = alpha_t + lr * (err - target_alpha)
        # If err=1 (miss), alpha increases.
        # If alpha increases, the interval width (which corresponds to 1-alpha) NARROWs?
        # Wait. Standard CQR interval is [q_alpha/2, q_1-alpha/2].
        # If alpha is larger (e.g. 0.5), interval is narrower.
        # So if we MISS (err=1), we want WIDER interval. So alpha should DECREASE.
        
        # Let's stick to update the *Q score* directly or use the standard ACI formula.
        # Gibbs & Candes: alpha_t+1 = alpha_t + gamma * (alpha_target - err_t)
        # If covered (err=0): alpha increases (narrower).
        # If miss (err=1): alpha decreases (wider).
        
        self.current_alpha = self.current_alpha + self.lr * (self.target_alpha - err)
        
        # Clip
        self.current_alpha = np.clip(self.current_alpha, 0.001, 0.999)
        return self.current_alpha
