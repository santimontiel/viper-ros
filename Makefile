USER_NAME := $(shell whoami)
IMAGE_NAME := viper_ros
TAG_NAME := v0.0.1
CONTAINER_NAME := $(IMAGE_NAME)_container
GPU_ID := 0

UID := $(shell id -u)
GID := $(shell id -g)

PATH_TO_URBANSYN := $(shell echo $$PATH_TO_URBANSYN)
PATH_TO_CITYSCAPES := $(shell echo $$PATH_TO_CITYSCAPES)

define run_docker
	@docker run -it --rm \
		--runtime=nvidia \
		--net host \
		--gpus '"device=$(GPU_ID)"' \
		--ipc host \
		--ulimit memlock=-1 \
		--ulimit stack=67108864 \
		--name=$(CONTAINER_NAME) \
		-u $(USER_NAME) \
		-v ./:/ros2_ws/src \
		-v $(PATH_TO_URBANSYN):/data/UrbanSyn \
		-v $(PATH_TO_CITYSCAPES):/data/cityscapes \
		-e TERM=xterm-256color \
		-e DISPLAY=$(DISPLAY) \
		$(IMAGE_NAME):$(TAG_NAME) \
		/bin/bash -c $(1)
endef

.PHONY: build run attach clear
build:
	docker build . -t $(IMAGE_NAME):$(TAG_NAME) --build-arg USER=$(USER_NAME) --build-arg UID=$(UID) --build-arg GID=$(GID)
	@echo "\nBuild complete!"
	@echo "Run 'make run' to start the container."

run:
	$(call run_docker, "source entrypoint.sh && bash")

attach:
	docker exec -it $(CONTAINER_NAME) /bin/bash -c bash

clear:
	@rm -rf .venv/
	@rm -rf viper_ros.egg-info/
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@echo "Cleaned up the project directory."