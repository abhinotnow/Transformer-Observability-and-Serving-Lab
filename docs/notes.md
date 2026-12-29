-- backlog here --
## Transformers notes


## PyTorch notes
- In PyTorch, loading models from trained weights takes a little bit of work. 
.pth files (state_dict) are just the trained numbers. its a plain dict mapping layer name -> tensor. ex: "blocks.0.sa.heads.0.keys.weight": Tensor(16, 64)
Theres no python code.
Then we have the model itself which is the blueprint/architecture. its the actual python code which tells about the layers, shapes, forward math, etc. 
model.load_state_dict(your_state_dict) pours those trained numbers into the actual matching layers in that empty blueprint to give you a model you can work with. 

## ONNX notes
ONNX:
- ONNX (Open Neural Network Exchange) is a standard representation for machine learning models
- It's framework independent. Like suppose you build a model in PyTorch. What if you wanted to switch to TensorFlow or use a runtime optimized for CPU inference? You don't need to recode your entire model to fit that framework. 
- ONNX gives us a framework independent representation of the model. 
- All it does it store the model as a computation graph. 
ex: Y = ReLU(Wx + b)
(
    THe graph contains nodes representing things like matrix mult, addition, ReLU activation..
    Connection between those nodes show how tensors flow through the NN.
    Also contains initializers which hold learned params like weights and biases.
)
A NN is just a collection of mathematical operations chained together in various ways. ONNX captures that in its purest form as a computation graph. Completely independent of how any framework might choose to represent its layers or functions or classes. 

ONNX Runtime (ORT):
- ONNX runtime is basically the engine that loads and runs the ONNX models. It's an open source inference engine.
Why ORT?:
    - Performance: optimizes computation graphs and can use optimized versions of mathematical operations
    - Hardware flexibility: can execute models on whatever u want, cpus, gpus, etc.
    - Language flexibility: Write in python, run in c++ or sumn
    - Deployment flexibility: deploy on edge devices, cloud, etc

ONNX Execution Providers Architecture (EP):
- Suppose you're running your model on a device with both CPU and GPU. You don't want to run all the graphs instructions on CPU. 
- ORT lets us partition the computation graph and assign supported operations to different providers.
ex: CPU, CUDA, TensorRT, CoreML, etc

- We go for two ONNX graphs to save on compute. For serving you just want the logits, you dont always want to see the attention tensors each time. So we save some overhead that would be present for copying tensors. 
- Our compute graph depends on a boolean value "requires_attention" to decide whether to give two tensors (logits and attention) or just one (logits). ONNX requires fixed output signature, it cant branch on a python bool. 
So for this we use wrapper modules. We wrap both cases in separate wrappers, one for serving with just logits and the other for inspection with both.
- dummy data is something we pass while exporting to ONNX so that first pytorch can run the model once on this fake input and watch every operation that happens before writing the entire architecture and weights to the .onnx file.
- dynamic axes is something we use for exporting models to ONNX. Essentially it tells ONNX dont hardcode the dummy data shapes i gave you, this stuff is gonna change in deployment. 
- FP32 to INT8 gave us a 3.6x drop (2.4M to 679K) when we ran quant_pre_process and quantize_dynamic(QInt8)
- quant_pre_process cleans up the graph and figures out every intermediate tensor's shape, then saves that cleaned copy to a temporary .pre.onnx file that we get rid of later. 
- quantize_dynamic walks through that cleaned graph frm before and shrinks the Linear/MatMul weights from 32-bit floats (4 bytes) to 8-bit integers (1 byte) (in our case here) and writes those final INT8s into a .onnx file. 

## Docker notes
- lets you package your app along with its dependencies such that it can run consistently on any device. solves the "it ran on my device" problem. 
- its a platform for packaging, distributing and running applications in isolated environments called containers. 

### imp terms:
1. Dockerfile: a text file containing instructions to build a Docker image. its like the recipe. Uses instructions like FROM, WORKDIR, COPY, RUN, CMD, etc. Ex:

```Dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install -r requirements.txt

COPY . .

CMD ["python", "main.py"]
```

2. Image: packaged, mostly immutable template used to create containers. contains the filesystem, dependencies and config to run ur app.
-  It's like a blueprint. A snapshot/template of your app based off the dockerfile.
- packaged app environment

3. Container: A running/stopped instance of an image. 
- Multiple containers can be created from the same image. 
- isolated app process

4. Docker registry: stores and distributes docker images. ex: Docker Hub. It's like github but for docker images. 

5. Docker compose: lets us define and manage multiple containers together using a YAML config file.
- really useful for backend dev. like say ur using pgsql db, redis cache and fastapi backend. managing separate containers is annoying. w this we just run together.
- docker compose up and docker compose down 
- Compose automatically creates a network for all the services we are wiring together. 

Dockerfile -(docker build)-> Image -(docker run)-> Container

### Containers vs VMs (how containers achieve isolation):
- VMs emulate the entire computer system including kernel, guest os, virtual hardware along with the app and its dependencies.
- Containers use the host OS's kernel but isolate processes and resources using OS features. 
- Containers are much lighter than VMs as they dont need their own guest os and kernel.
- Important Linux technologies for containers:
    - Namespaces: isolate things like processes, network interfaces and users.
    - Cgroups (control groups): control and account for resource usage like CPU and memory.

- mac doesnt have a Linux kernel. So docker desktop runs a lightweight Linux VM behind the scenes to let containers work. 

### Imp commands: 
docker build - Build an image
docker run - Create and start a container
docker ps - List running containers
docker ps -a - List all containers
docker images - List local images
docker pull	- Download an image
docker push	- Upload an image
docker stop	- Stop a container
docker start - Start an existing container
docker restart - Restart a container
docker rm - Remove a container
docker rmi - Remove an image
docker logs - View container logs
docker exec - Execute a command inside a running container

ex: 
docker logs -f container_name
Follow container logs in real time.

docker exec -it container_name bash
Open an interactive shell inside a container (if Bash is installed).

### Production patterns:
1. Multi-stage build: You do multiple stage build so that all the download and unpacking and other builds arent there in the final image, just only need from the finished venv and all. 
```dockerfile
# Toy example
FROM python:3.12-slim AS builder
# ... install deps into /app/.venv ...

FROM python:3.12-slim AS runtime
COPY --from=builder /app/.venv /app/.venv
```

2. layer caching: Docker caches every COPY/RUN step from top to bottom. so if you put your source code at the bottom then dependencies, then every single time you change even a single line in code those heavy packages get reinstalled over and over again. So arrange in such a way that the stuff u wont mess with are at the bottom and vice versa. 

3. Non-root user (appuser): By default containers run as root. By creating a low privilege user we limit the blast radius in case the api is ever compromised. 
Non-root is one layer of security
You can harden containers further with:
- Read-only root filesystem.
- Dropping unnecessary Linux capabilities.
- Resource limits.
- Restricting network access.
- Avoiding unnecessary packages in the image.

4. Exec-form CMD: commands are in the form of JSON arrays, not shell strings. 
ex: CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]