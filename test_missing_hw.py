#!/usr/bin/env python3
"""Step 7b: verify the REAL record_iq degrades gracefully when hackrf_transfer is absent.
The checkpoint pickle references __main__.EnhancedTemporalModel, so we define that
class in __main__ (this script) before importing ScannerWithModel, then call the
real SignalScanner.record_iq with hackrf_transfer hidden from PATH.
"""
import os, sys
import numpy as np
import torch, torch.nn as nn

# Hide hackrf_transfer: point PATH at an empty dir
os.makedirs("/tmp/emptybin", exist_ok=True)
os.environ["PATH"] = "/tmp/emptybin"

# Provide __main__.EnhancedTemporalModel so the checkpoint pickle resolves.
class EnhancedTemporalModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=5, stride=1, padding=2), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=9, stride=2, padding=4), nn.ReLU(),
            nn.AdaptiveMaxPool1d(64))
        self.rnn = nn.GRU(input_size=256, hidden_size=256, num_layers=3, batch_first=True, dropout=0.3)
        el = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=1024, dropout=0.3, batch_first=True)
        self.transformer = nn.TransformerEncoder(el, num_layers=3)
        self.fc = nn.Sequential(nn.Linear(256,128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128,num_classes))
    def forward(self, iq_signal):
        x = self.cnn(iq_signal).permute(0,2,1)
        x,_ = self.rnn(x)
        x = self.transformer(x)
        x = torch.mean(x, dim=1)
        return self.fc(x)

import ScannerWithModel as S  # noqa: E402  (module-level load now resolves via __main__)

scanner = S.SignalScanner(canvas=None)
which = os.popen('which hackrf_transfer 2>/dev/null').read().strip()
print(f"[test] hackrf_transfer in PATH? -> {which or 'NOT FOUND (good)'}")

# Call the REAL record_iq. Before the fix this raised FileNotFoundError.
try:
    iq = scanner.record_iq(2400000000)
    print(f"[test] record_iq returned: {iq!r}  (no exception -> GRACEFUL)")
    assert iq is None, "expected None when hardware missing"
    print("[test] TEST B PASS: missing hardware degrades gracefully (returns None)")
except FileNotFoundError as e:
    print(f"[test] record_iq RAISED FileNotFoundError: {e}  (NOT graceful)")
    sys.exit(1)
except Exception as e:
    print(f"[test] record_iq raised unexpected {type(e).__name__}: {e}")
    sys.exit(2)

print("[test] run-loop: 'if iq is None or len(iq)==0: continue' -> skips classify cleanly")
print("[test] ALL DONE")
