---
title: Email Triage Env Environment Server
emoji: 📯
colorFrom: green
colorTo: yellow
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

<div align="center">

<img src="assets/banner.svg" alt="Email triage environment" width="100%">

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

[How it works](#how-it-works) · [Run it](#run-it) · [Limitations](#limitations)

</div>

# Email triage environment

An [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment for testing how well an AI agent handles an inbox. The agent sees 8 emails and must choose the right action for each: delete, classify, reply or escalate.

## At a glance

- **8 emails, 4 actions**, with a graded reward for every decision
- Runs locally, as a server or in Docker
- Works with any OpenAI-compatible language model API

## How it works

`reset()` returns the inbox, with each email's subject, type and priority. The agent then sends one text command per step:

| Command | Use for |
|---|---|
| `DELETE <id>` | Spam |
| `CLASSIFY <id> <LOW\|MEDIUM\|HIGH>` | Routine internal email |
| `REPLY <id>` | Client questions |
| `ESCALATE <id>` | Urgent problems |

### Rewards

| Outcome | Reward |
|---|---:|
| Correct classify, right priority | +1.5 |
| Correct delete, reply or escalate | +1.0 |
| Correct classify, wrong priority | +0.7 |
| Escalating a high-priority email that only needed a reply | +0.3 |
| Email already handled | −0.1 |
| Invalid command or unknown email | −0.2 |
| Wrong action | −0.5 |
| Deleting a real email | −1.0 |

A perfect run earns 9.0. `inference.py` divides the total by 9.0 to give a score from 0 to 1.

## Run it

```bash
git clone https://github.com/Anjali845-git/email-triage-env.git
cd email-triage-env
pip install "openenv-core[core]" openai
```

Try it without a model:

```python
from models import EmailTriageAction
from server.email_triage_env_environment import EmailTriageEnvironment

env = EmailTriageEnvironment()
print(env.reset().echoed_message)

result = env.step(EmailTriageAction(message="DELETE 1"))
print(result.reward, result.echoed_message)   # 1.0 CORRECT: deleted spam [1]. ...
```

Test a language model through an OpenAI-compatible API:

```bash
export HF_TOKEN=your_token
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct   # default
python inference.py
```

Start the server:

```bash
uvicorn server.app:app --port 8000
```

Or with Docker:

```bash
docker build -t email_triage_env-env:latest -f server/Dockerfile .
docker run -p 8000:8000 email_triage_env-env:latest
```

## Structure

```
server/email_triage_env_environment.py   Emails, rules and rewards
server/app.py                            FastAPI server
models.py                                Action and observation types
client.py                                Client for a running server
inference.py                             Runs a language model on the task
openenv.yaml                             OpenEnv settings
```

## Limitations

- The inbox is the same 8 emails every time, so an agent could memorise it.
- Emails have a subject line only, and their type and priority are given to the agent.
- `REPLY` scores the choice to reply, not the text of a reply.

---

<div align="center">

**Anjali Singh** · [More projects](https://github.com/Anjali845-git)

</div>
