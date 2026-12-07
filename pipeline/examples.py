"""Lazy BRISC test examples; no dataset download during app startup."""
import os
import random
from pathlib import Path
from threading import Lock
from PIL import Image

CLASSES = {'glioma', 'meningioma', 'pituitary', 'no_tumor'}
EXTENSIONS = {'.png', '.jpg', '.jpeg'}


class RandomExamples:
    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)
        self._examples = None
        self._lock = Lock()

    @staticmethod
    def _find(root):
        root = Path(root).expanduser()
        candidates = [root, root / 'classification_task' / 'test',
                      root / 'brisc2025' / 'classification_task' / 'test']
        for directory in candidates:
            paths = sorted(p for p in directory.glob('*/*') if p.is_file()
                           and p.suffix.lower() in EXTENSIONS and p.parent.name in CLASSES)
            if paths:
                return paths
        return []

    def _load(self):
        configured = os.environ.get('BRISC_DATA_DIR')
        if configured:
            paths = self._find(configured)
            if not paths:
                raise FileNotFoundError('BRISC_DATA_DIR has no labeled classification test images.')
            return paths
        for root in (self.base_dir / 'examples', self.base_dir / 'brisc2025', self.base_dir):
            paths = self._find(root)
            if paths:
                return paths
        import kagglehub
        root = kagglehub.dataset_download('briscdataset/brisc2025')
        paths = self._find(root)
        if not paths:
            raise FileNotFoundError('Could not locate classification_task/test in BRISC download.')
        return paths

    def random_image(self):
        with self._lock:
            if self._examples is None:
                self._examples = self._load()
            # Use the actual image file and its parent label, not feature archive order.
            path = random.choice(self._examples)
        with Image.open(path) as image:
            return image.convert('RGB'), path.parent.name
