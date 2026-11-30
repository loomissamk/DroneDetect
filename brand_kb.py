"""brand_kb.py — Drone / RC transmitter brand & RF knowledge base.

7-class label set matching Kaggle noisy-drone-rf-signal-classification:
  0=DJI, 1=FutabaT14, 2=FutabaT7, 3=Graupner, 4=Noise, 5=Taranis, 6=Turnigy

Each brand has characteristic RF bands, modulation, and symbol-rate ranges.
Used by the hybrid identifier to map observed RF features -> brand, and to
drive intercede (jamming / code-injection) plans.

Sources: public vendor specs (DJI OcuSync/Lightbridge, Futaba T4P/T14,
Graupner M12/M16, Taranis X9, Turnigy 9X) plus the original Kaggle
drone-RF label set. Frequencies in MHz.
"""

# Kaggle class index -> brand name (MUST match dataset y values)
KAGGLE_LABELS = ["DJI", "FutabaT14", "FutabaT7", "Graupner", "Noise", "Taranis", "Turnigy"]
NUM_CLASSES = len(KAGGLE_LABELS)

BRANDS = [
    # name,        bands_mhz,            modulation,        sym_rate_ksym,  notes
    ("DJI",        [2400, 5800],         "OFDM/OcuSync",    200,  "Lightbridge/OcuSync, wideband, 2.4/5.8"),
    ("FutabaT14",  [2400],              "FHSS/PPM",        40,   "T14SG 14ch, 2.4 FHSS"),
    ("FutabaT7",   [2400],              "FHSS/PPM",        30,   "T7 7ch, 2.4 FHSS"),
    ("Graupner",   [2400, 865],         "FHSS/PPM",        35,   "M12/M16, 2.4 + 865"),
    ("Noise",      [0, 0],              "flat",            0,    "thermal / no carrier"),
    ("Taranis",    [2400],              "FHSS/PPM",        45,   "X9D/X9E, 2.4 FHSS, high ch"),
    ("Turnigy",    [2400],              "FHSS/PPM",        25,   "9X/PL7, 2.4 FHSS"),
]

LABELS = KAGGLE_LABELS  # alias for backward compat

# Per-brand synthetic signature params (center offset in MHz from 2.4G base,
# modulation type, symbol rate) used to generate training data + demo signals.
SIG = {
    "DJI":       {"off_mhz": 0.0,  "mod": "ofdm",   "sym": 200, "bw_mhz": 20},
    "FutabaT14": {"off_mhz": 0.2,  "mod": "fhss",   "sym": 40,  "bw_mhz": 2},
    "FutabaT7":  {"off_mhz": -0.2, "mod": "fhss",   "sym": 30,  "bw_mhz": 1.5},
    "Graupner":  {"off_mhz": 0.4,  "mod": "fhss",   "sym": 35,  "bw_mhz": 2},
    "Noise":     {"off_mhz": 0.0,  "mod": "noise",  "sym": 0,   "bw_mhz": 0},
    "Taranis":   {"off_mhz": -0.5, "mod": "fhss",   "sym": 45,  "bw_mhz": 2.5},
    "Turnigy":   {"off_mhz": 0.3,  "mod": "fhss",   "sym": 25,  "bw_mhz": 1},
}

# Intercede plans per brand: jamming band + injection vector.
INTERCEDE = {
    "DJI":       {"jam_mhz": 2400, "method": "wideband-ofdm-jam", "inject": "ocusync-ack-drop"},
    "FutabaT14": {"jam_mhz": 2400, "method": "fhss-hopping-jam",  "inject": "ppm-frame-inject"},
    "FutabaT7":  {"jam_mhz": 2400, "method": "fhss-hopping-jam",  "inject": "ppm-frame-inject"},
    "Graupner":  {"jam_mhz": 2400, "method": "fhss-hopping-jam",  "inject": "ppm-frame-inject"},
    "Noise":     {"jam_mhz": 0,    "method": "none",              "inject": "none"},
    "Taranis":   {"jam_mhz": 2400, "method": "fhss-hopping-jam",  "inject": "sbus-frame-inject"},
    "Turnigy":   {"jam_mhz": 2400, "method": "fhss-hopping-jam",  "inject": "ppm-frame-inject"},
}
