import torch
from torch import nn

from waybe_gradtrace import GradTracer


def train(cnn=False, device="cpu", amp=False):
    torch.manual_seed(13)
    torch.set_num_threads(2)
    net = (
        nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(), nn.Flatten(), nn.Linear(144, 3))
        if cnn
        else nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    events = []
    with GradTracer(net, callback=events.append) as tracer:
        for step in range(12):
            opt.zero_grad()
            for micro in range(2):
                tracer.begin(step, micro)
                x = torch.randn((8, 1, 8, 8) if cnn else (8, 8), device=device)
                with torch.autocast(device, enabled=amp):
                    loss = net(x).float().square().mean() / 2
                scaler.scale(loss).backward()
            if amp:
                tracer.record_gradients(scaled=True)
            scaler.unscale_(opt)
            tracer.record_gradients(loss=loss)
            tracer.before_step()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)
            tracer.record_gradients(stage="post_clip")
            scaler.step(opt)
            scaler.update()
            tracer.after_step()
    assert any(r.get("update", 0) > 0 for r in tracer.rows)
    return tracer


if __name__ == "__main__":
    for cnn in (False, True):
        t = train(cnn)
        print("CNN" if cnn else "MLP", len(t.rows), "records")
    if torch.cuda.is_available():
        print("CUDA AMP", len(train(True, "cuda", True).rows))
