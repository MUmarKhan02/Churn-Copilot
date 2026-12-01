"""Write requirements.txt with the exact versions installed in this environment."""
from importlib.metadata import PackageNotFoundError, version

PACKAGES = ["scikit-learn", "pandas", "numpy", "scipy", "xgboost", "shap", "imbalanced-learn",
            "pyyaml", "matplotlib", "pyarrow", "joblib", "torch"]
lines = []
for name in PACKAGES:
    try:
        lines.append(f"{name}=={version(name)}")
    except PackageNotFoundError:
        print("not installed, skipped:", name)
with open("requirements.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote requirements.txt with {len(lines)} pinned packages")
print("\n".join(lines))

