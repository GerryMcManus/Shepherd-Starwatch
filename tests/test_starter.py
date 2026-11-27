import hashlib
import importlib.util
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import torch
from torch.utils.data import DataLoader

from trail_id.model import TinyUNet, segmentation_loss
from trail_id.synthetic import SyntheticTrails


def test_segmentation_contract_and_gradients():
    torch.set_num_threads(2)
    images, masks = next(iter(DataLoader(SyntheticTrails(count=2, size=33), batch_size=2)))
    model = TinyUNet(width=4)
    logits = model(images)
    assert logits.shape == masks.shape == (2, 1, 33, 33)
    loss = segmentation_loss(logits, masks)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.output.weight.grad is not None
    assert torch.isfinite(model.output.weight.grad).all()


def test_synthetic_samples_are_repeatable_and_include_background():
    dataset = SyntheticTrails(count=4)
    assert torch.equal(dataset[0][0], dataset[0][0])
    assert dataset[0][1].sum() > 0
    assert dataset[3][1].sum() == 0


def test_download_restarts_if_server_ignores_resume(tmp_path):
    module_path = Path(__file__).parents[1] / "scripts" / "download_data.py"
    spec = importlib.util.spec_from_file_location("download_data", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    payload = b"verified-small-test-file"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)  # Deliberately ignore the client's Range header.
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    target = tmp_path / "sample.zip"
    target.with_name("sample.zip.part").write_bytes(b"interrupted-prefix")
    try:
        module.download(f"http://127.0.0.1:{server.server_port}/sample", target,
                        hashlib.md5(payload).hexdigest())
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    assert target.read_bytes() == payload
    assert not target.with_name("sample.zip.part").exists()
