# audioflow

Two web apps for reshaping sound with generative models, and the server they share.
They were made for a class at MIT.

- **FlowEdit** (`hub/web/index.html`, live at https://audioflow.csail.mit.edu): record or
  upload a sound, describe it and what it should become, then morph between the two in the browser.
- **LatentFT** (`hub/web/latentft.html`, live at https://latentft.csail.mit.edu): vary or blend
  music by timescale, keeping its slow or fast changes and regenerating the rest.

The live sites need an access token to render.

## How it works

    browser / CLI  -->  hub (hub/server.py)  <--  worker (hub/worker.py)  -->  FlowEdit server (run_flowedit.py)
                        queue, pages, history      polls for jobs               the model, on a GPU

The worker only makes outbound connections, so the GPU machine needs no open ports. The pages are
plain HTML and WebAudio with no build step.

| Path | What it is |
| --- | --- |
| `hub/server.py` | FastAPI queue and API; routes and settings are listed at the top of the file |
| `hub/web/` | the two pages, and credits for the sample clips |
| `hub/history.py` | personal tokens and saved morphs |
| `hub/latentft_store.py` | cache and saved sessions for LatentFT |
| `hub/library_api.py`, `hub/library/` | searchable sound library (FSD50K, xeno-canto) |
| `hub/worker.py` | runs beside the model server and fetches jobs |
| `run_flowedit.py` | FlowEdit on Stable Audio 3, with a Gradio UI and `POST /generate` |
| `omni/` | optional caption and prompt-rewriting server (Qwen Omni) |
| `flowedit_client.py` | command-line client, standard library only |
| `stable_audio_3/` | Stability AI's model code, with FlowEdit sampling added |

## Run it

You need [uv](https://docs.astral.sh/uv/). The hub runs on any machine:

    cd hub
    export FLOWEDIT_CLIENT_TOKENS=me:my-token FLOWEDIT_WORKER_TOKEN=worker-token
    export FLOWEDIT_HISTORY=./history
    uv run python server.py                      # http://127.0.0.1:8080

Rendering needs an NVIDIA GPU, and access to the Stable Audio 3 weights on Hugging Face.
From the repo root, in two more terminals:

    uv run --extra ui python run_flowedit.py --pretrained-name medium --port 7894

    FLOWEDIT_WORKER_TOKEN=worker-token python3 hub/worker.py --hub http://127.0.0.1:8080 \
        --server http://127.0.0.1:7894/generate --model stable-audio-3-medium --features n_max

Then open the page and enter `my-token`, or use the client:

    python3 flowedit_client.py in.wav --url http://127.0.0.1:8080/generate --token my-token \
        --src "a person breathing" --tar "a harmonium drone"

Tests need no GPU: `cd hub && uv run pytest`. `hub/deploy/` has a systemd unit and an example settings file.

## Not included

- **The LatentFT model and its worker.** The page and server code are here, but rendering needs a
  worker that isn't. For teaching material and a Python client, see
  [latentft-class](https://github.com/HAI-Res/latentft-class).
- **Audio.** The sample clips, loops and track lists are left out, so those menus are empty or won't
  play. `hub/samples/build_samples.py` rebuilds the FlowEdit samples.

## Credits

- FlowEdit: Kulikov et al., [*FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow
  Models*](https://arxiv.org/abs/2412.08629). The audio version started from Nithya Shikarpur's
  [hackathon-flowedit](https://github.com/snnithya/hackathon-flowedit).
- LatentFT: Mason Wang and Anna Huang, *Latent Fourier Transform*, ICLR 2026.
- Stable Audio 3: Stability AI. Its code is MIT-licensed; the weights have their own terms.
- Web apps and hub: Jon Myers, HAI-Res, MIT.

## License

MIT, see [LICENSE](LICENSE). Model weights and third-party audio keep their own licenses.
