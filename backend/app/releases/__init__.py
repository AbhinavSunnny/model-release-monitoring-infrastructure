"""Project 09 model-release runtime package.

This package contains the serving-side release control plane. MLflow remains
outside the inference container; registered model versions are exported as
verified, versioned joblib artifacts before they are loaded here.
"""
