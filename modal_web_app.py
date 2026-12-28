import modal

app = modal.App("pricelens-web")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extra_options="--no-dev")
    .env({
        "PUBLIC_DEMO": "true",
        "PRICER_PREPROCESSOR_MODEL": "groq/openai/gpt-oss-20b",
        "PYTHONPATH": "/app",
    })
    .workdir("/app")
    .add_local_file(
        "memory.json", "/app/memory.json", copy=True
    )
    .add_local_dir(
        "products_vectorstore",
        "/app/products_vectorstore",
        copy=True
    )
    .add_local_dir("agents", "/app/agents")
    .add_local_dir("accessories", "/app/accessories")
    .add_local_file("pricelens.py", "/app/pricelens.py")
    .add_local_file(
        "deal_agent_framework.py",
        "/app/deal_agent_framework.py"
    )
    .add_local_file("log_utils.py", "/app/log_utils.py")
)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("pricelens-api-keys")],
    cpu=2,
    memory=4096,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=900,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    import gradio as gr
    from fastapi import FastAPI
    from pricelens import App

    demo = App().build()
    demo.queue(max_size=4)

    return gr.mount_gradio_app(
        FastAPI(),
        demo,
        path="/"
    )