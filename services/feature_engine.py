"""Model runtime loaded only by feature workers, never by the queue API."""
import hashlib
import io
import os
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torchvision import transforms

MODEL = Path(os.environ.get('SSCD_MODEL', Path(__file__).resolve().parents[1] / 'sscd_disc_mixup.torchscript.pt'))
PREPROCESS_ID = 'exif-white-firstframe-short288-imagenet-v1'
MODEL_SHA256 = hashlib.sha256(MODEL.read_bytes()).hexdigest()
MODEL_ID = MODEL_SHA256 + '/' + PREPROCESS_ID
DEVICE = os.environ.get('SSCD_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(int(os.environ.get('SSCD_TORCH_THREADS', '4')))
MODEL_OBJECT = torch.jit.load(str(MODEL), map_location=DEVICE).eval()
TRANSFORM = transforms.Compose([
    transforms.Resize(288), transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


def embedding(data):
    return embedding_batch([data])[0]


def embedding_batch(data_items):
    tensors=[]
    for data in data_items:
        with Image.open(io.BytesIO(data)) as source:
            image=ImageOps.exif_transpose(source).convert('RGBA')
            image=Image.alpha_composite(Image.new('RGBA',image.size,'white'),image).convert('RGB')
            tensors.append(TRANSFORM(image))
    groups={}
    for index,tensor in enumerate(tensors):groups.setdefault(tuple(tensor.shape),[]).append((index,tensor))
    results=[None]*len(tensors)
    with torch.inference_mode():
        for group in groups.values():
            tensor=torch.stack([item[1] for item in group]).to(DEVICE)
            vectors=torch.nn.functional.normalize(MODEL_OBJECT(tensor).float(),dim=1).cpu().tolist()
            for (index,_),vector in zip(group,vectors):results[index]=vector
    if any(len(v)!=512 or not all(map(lambda x:abs(x)<float('inf'),v)) for v in results):
        raise ValueError('Model returned invalid 512-dimensional embeddings')
    return results
