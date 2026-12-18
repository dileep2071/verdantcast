import json

CONFIG = json.loads(r'''{
  "index": 3,
  "slug": "crop_disease",
  "folder": "03_Crop_Disease_Outbreaks",
  "short": "VerdantCast",
  "title": "Deep Learning-Based Prediction of Crop Disease Outbreaks Using Weather Patterns and Plant Health Indicators",
  "tagline": "Give every leaf an earlier warning.",
  "domain": "Precision agriculture studio",
  "layout": "botanical",
  "icon": "leaf",
  "colors": {
    "bg": "#f3f0e6",
    "surface": "#fffdf5",
    "surface2": "#e4eddc",
    "text": "#18392d",
    "muted": "#61766a",
    "accent": "#2f7d5b",
    "accent2": "#d49a3a",
    "warm": "#c65d3b"
  },
  "features": [
    {
      "name": "temperature_c",
      "label": "Air temperature",
      "unit": "°C",
      "range": [
        12,
        43
      ],
      "default": 31,
      "description": "Average canopy-level air temperature.",
      "kind": "numeric"
    },
    {
      "name": "relative_humidity_pct",
      "label": "Relative humidity",
      "unit": "%",
      "range": [
        25,
        100
      ],
      "default": 88,
      "description": "Humidity around the crop canopy.",
      "kind": "numeric"
    },
    {
      "name": "leaf_wetness_hours",
      "label": "Leaf wetness",
      "unit": "hours",
      "range": [
        0,
        24
      ],
      "default": 15,
      "description": "Duration of moisture on leaf surfaces.",
      "kind": "numeric"
    },
    {
      "name": "rainfall_mm_7d",
      "label": "Rainfall, seven days",
      "unit": "mm",
      "range": [
        0,
        240
      ],
      "default": 155,
      "description": "Accumulated rainfall over the past week.",
      "kind": "numeric"
    },
    {
      "name": "ndvi",
      "label": "NDVI",
      "unit": "index",
      "range": [
        0.1,
        0.95
      ],
      "default": 0.48,
      "description": "Normalized vegetation vigor indicator.",
      "kind": "numeric"
    },
    {
      "name": "leaf_area_index",
      "label": "Leaf area index",
      "unit": "index",
      "range": [
        0.2,
        7
      ],
      "default": 2.1,
      "description": "Leaf surface area relative to ground area.",
      "kind": "numeric"
    },
    {
      "name": "soil_moisture_pct",
      "label": "Soil moisture",
      "unit": "%",
      "range": [
        5,
        95
      ],
      "default": 72,
      "description": "Simulated root-zone moisture.",
      "kind": "numeric"
    },
    {
      "name": "wind_speed_kmh",
      "label": "Wind speed",
      "unit": "km/h",
      "range": [
        0,
        70
      ],
      "default": 38,
      "description": "Wind affecting spore dispersal.",
      "kind": "numeric"
    },
    {
      "name": "solar_radiation_w_m2",
      "label": "Solar radiation",
      "unit": "W/m²",
      "range": [
        50,
        1100
      ],
      "default": 420,
      "description": "Solar energy reaching the crop.",
      "kind": "numeric"
    },
    {
      "name": "plant_health_score",
      "label": "Plant health score",
      "unit": "score",
      "range": [
        0,
        100
      ],
      "default": 38,
      "description": "Composite synthetic visual-health indicator.",
      "kind": "numeric"
    }
  ],
  "target": {
    "name": "disease_outbreak",
    "label": "Disease outbreak",
    "kind": "binary",
    "classes": [
      "Lower outbreak pattern",
      "Outbreak likely"
    ],
    "unit": "risk class",
    "description": "Synthetic crop-disease outbreak label."
  },
  "model": {
    "family": "deep_mlp",
    "label": "Deep feedforward neural network · 96–48–24",
    "task": "classification",
    "deep": true
  },
  "stages": [
    "Field data vault",
    "Crop-schema scan",
    "Ten-indicator mapping",
    "Leaf-signal diagnostics",
    "Agri-feature fusion",
    "Field holdout split",
    "Deep network training",
    "Outbreak validation",
    "Network serialization",
    "SQLite result commit"
  ],
  "engineering": [
    {
      "name": "wetness_humidity_index",
      "op": "multiply",
      "left": 2,
      "right": 1
    },
    {
      "name": "radiation_ndvi_ratio",
      "op": "ratio",
      "left": 8,
      "right": 4
    },
    {
      "name": "health_moisture_balance",
      "op": "subtract",
      "left": 9,
      "right": 6
    }
  ],
  "hero_prompt": "Luxurious agricultural editorial photograph of lush green crop leaves with water droplets at golden sunrise, a subtle holographic plant-health scan and warm earth tones, cinematic depth, premium agritech magazine style, no text, no logos, wide hero composition",
  "prediction_noun": "crop disease outbreak risk",
  "disclaimer": "Synthetic agronomic demonstration only. Not a plant-pathology diagnosis or spray recommendation; confirm real outbreaks with a qualified agronomist and laboratory analysis.",
  "port": 5003,
  "rows": 1250,
  "seed": 7591,
  "dataset_file": "crop_disease_synthetic.csv",
  "dataset_zip": "crop_disease_dataset.zip",
  "multimodal": false,
  "version": "1.0.0"
}''')
