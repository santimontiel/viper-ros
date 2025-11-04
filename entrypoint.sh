#!/bin/bash
cd ../
colcon build
. install/setup.bash
cd src/
clear


echo -e "\n-----------------------------------------------------------------------------------------\n"
figlet -c "ViPER"
echo -e "\n------------------------------------ System info ----------------------------------------\n"

echo "✅ Packages compiled and workspace sourced."
echo -e ""

# Update uv project installation
echo "🔄 Checking virtual environment..."
if [ ! -d ".venv" ]; then
  echo " .venv not found — updating virtual environment..."

  # Run uv sync and capture output
  if ! uv sync --link-mode=copy; then
    echo "❌ uv sync failed, cleaning up..."
    rm -rf .venv
    exit 1
  fi

  echo "✅ .venv updated"
else
  echo "✅ .venv found"
fi

# Get current username and store in a local variable
CURRENT_USER=$(whoami)

# Check if CUDA is available
echo -e "\n🔍 Checking GPU and CUDA availability..."
if ! uv run --preview-features extra-build-dependencies python -c "import torch" 2>/dev/null; then
    echo -e "❌ \033[91m\033[1mFailed to import torch\033[0m"
    echo -e "   Please check your PyTorch installation!"
else

    CUDA_AVAILABLE=$(uv run --preview-features extra-build-dependencies python -c "import torch; print(torch.cuda.is_available())")
    if [ "$CUDA_AVAILABLE" == "True" ]; then
        echo -e "✅ \033[92m\033[1mPyTorch is working properly with the GPU.\033[0m"
        echo -e "📍 GPU Information:"
        uv run --preview-features extra-build-dependencies python -c "import torch; print(f'   - CUDA version:     {torch.version.cuda}')"
        uv run --preview-features extra-build-dependencies python -c "import torch; print(f'   - Device name:      {torch.cuda.get_device_name(0)}')"
        uv run --preview-features extra-build-dependencies python -c "import torch; print(f'   - Number of GPUs:   {torch.cuda.device_count()}')"
    else
        echo -e "❌ \033[91m\033[1mCUDA is not available!\033[0m"
        echo -e "   Check your PyTorch installation"
    fi
fi

echo -e "\n-----------------------------------------------------------------------------------------\n"