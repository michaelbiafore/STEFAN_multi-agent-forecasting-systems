Thank you for joining my workshop, Building Multi-Agent Forecasting Systems, this Saturday, June 27, 10:00 AM–5:00 PM ET.

We'll spend the day running, taking apart, and scoring a real multi-agent forecasting system — so a few minutes of setup beforehand will pay off. 

Download the materials

Everything is in one package — multi-agent-forecasting-systems.zip: https://www.dropbox.com/scl/fi/4oilys2irixz6ncu68rdc/multi-agent-forecasting-systems.zip?rlkey=mj09dtxhtmbqe0mu33gjfldba&dl=0

Unzip it into a local folder. It contains the forecasting system, the ten notebooks, and a SETUP.md with full OS-by-OS instructions (macOS, Linux, and Windows via WSL). The short version is below.

15-minute setup

To run the system live, please grab two API keys: an OpenRouter key (one key covers all models — ~$5 in credit covers the whole day) and a free Tavily key (web search; free tier, no card required). Both take two minutes — the links and the exact .env lines are in the package README.md. Everything also falls back to a no-keys offline mode if you get stuck, so you're never blocked.

1. Install uv (a fast Python manager that handles the rest). macOS / Linux:

curl -LsSf https://astral.sh/uv/install.sh | sh

Restart your terminal. On Windows, please use WSL2 (Ubuntu) and follow the Linux steps inside it — see SETUP.md for the one-line WSL install.

2. One environment for everything (from the unzipped folder):

uv sync --extra notebooks

unzip dist/workshop-fixtures.zip -d var/

3. Add your keys — copy .env.example to .env and paste your OpenRouter and Tavily keys (see README.md for the exact lines). You can skip this and run offline, but live is the real thing.

4. Run both halves — same environment:

uv run aia serve        # the system → http://localhost:8501

uv run jupyter lab      # the notebooks → http://localhost:8888

You're ready when the dashboard opens at localhost:8501 with forecasts and their agent traces, and Jupyter opens at localhost:8888. The notebooks are meant to be run — open one and Run All; with your keys in .env set RUN_LIVE = True to run against a live model, or leave it off to step through in deterministic offline mode.

Prefer Docker? docker compose up builds one image and starts both the dashboard and Jupyter. Details in SETUP.md.

If the setup gives you trouble

Don't worry — bring your laptop, and we'll sort it out in the first session. Everything also works from the offline fixtures and the notebook outputs, so you'll be able to follow along regardless. If you hit a wall before Saturday, reply here, and I'll help.

I look forward to meeting you soon!

Stefan