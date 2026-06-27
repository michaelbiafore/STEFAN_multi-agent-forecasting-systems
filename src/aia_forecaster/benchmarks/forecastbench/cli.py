"""CLI commands for ForecastBench integration.

Usage:
    aia forecastbench list          # List available question sets
    aia forecastbench download      # Download latest question set
    aia forecastbench run           # Run forecasts on question set
    aia forecastbench submit        # Generate submission file
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from aia_forecaster.benchmarks.forecastbench.adapter import ForecastBenchAdapter
from aia_forecaster.benchmarks.forecastbench.client import ForecastBenchClient
from aia_forecaster.benchmarks.forecastbench.runner import ForecastBenchRunner
from aia_forecaster.benchmarks.forecastbench.submission import SubmissionBuilder

app = typer.Typer(name="forecastbench", help="ForecastBench benchmark integration")
console = Console()


@app.command("list")
def list_question_sets(
    cache_dir: str = typer.Option("./var/forecastbench", help="Cache directory"),
) -> None:
    """List available ForecastBench question sets."""
    with ForecastBenchClient(cache_dir=cache_dir) as client:
        sets = client.list_available_question_sets()

    if not sets:
        console.print("[yellow]No question sets found[/yellow]")
        return

    table = Table(title="Available ForecastBench Question Sets")
    table.add_column("Question Set ID", style="cyan")
    table.add_column("Due Date", style="green")
    table.add_column("Status")

    for qs_id in sets[:20]:  # Show most recent 20
        due_date = qs_id.replace("-llm", "")
        # Check if cached
        cache_path = Path(cache_dir) / f"{qs_id}.json"
        status = "[green]cached[/green]" if cache_path.exists() else ""
        table.add_row(qs_id, due_date, status)

    console.print(table)
    console.print(f"\nTotal: {len(sets)} question sets available")


@app.command("download")
def download_question_set(
    question_set: str | None = typer.Argument(
        None, help="Question set ID (e.g., 2025-03-02-llm). Default: latest"
    ),
    cache_dir: str = typer.Option("./var/forecastbench", help="Cache directory"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-download even if cached"),
) -> None:
    """Download a ForecastBench question set."""
    with ForecastBenchClient(cache_dir=cache_dir) as client:
        if question_set is None:
            question_set = client.get_latest_question_set_id()
            if question_set is None:
                console.print("[red]No question sets available[/red]")
                raise typer.Exit(1)

        console.print(f"Downloading question set: [cyan]{question_set}[/cyan]")

        try:
            path = client.download_question_set(question_set, force=force)
            console.print(f"[green]Downloaded to:[/green] {path}")

            # Show summary
            qs = client.parse_question_set(path, question_set)
            console.print(f"\n  Questions: {len(qs.questions)}")
            console.print(f"  Market questions: {len(qs.market_questions)}")
            console.print(f"  Dataset questions: {len(qs.dataset_questions)}")
            console.print(f"  Due date: {qs.forecast_due_date}")

        except Exception as e:
            console.print(f"[red]Download failed:[/red] {e}")
            raise typer.Exit(1) from e


@app.command("info")
def show_question_set_info(
    question_set: str | None = typer.Argument(
        None, help="Question set ID. Default: latest cached"
    ),
    cache_dir: str = typer.Option("./var/forecastbench", help="Cache directory"),
) -> None:
    """Show details about a question set."""
    with ForecastBenchClient(cache_dir=cache_dir) as client:
        qs = client.load_question_set(question_set)

    adapter = ForecastBenchAdapter(qs)
    task_counts = adapter.get_task_count()

    console.print(f"\n[bold]Question Set:[/bold] {qs.question_set}")
    console.print(f"[bold]Due Date:[/bold] {qs.forecast_due_date}")
    if qs.freeze_datetime:
        console.print(f"[bold]Freeze Time:[/bold] {qs.freeze_datetime}")

    console.print("\n[bold]Questions:[/bold]")
    console.print(f"  Market questions: {task_counts['market_questions']}")
    console.print(f"  Dataset questions: {task_counts['dataset_questions']}")

    console.print("\n[bold]Forecast Tasks:[/bold]")
    console.print(f"  Market tasks: {task_counts['market_tasks']} (1 per question)")
    console.print(f"  Dataset tasks: {task_counts['dataset_tasks']} (up to 8 horizons each)")
    console.print(f"  [cyan]Total tasks: {task_counts['total_tasks']}[/cyan]")

    # Show source breakdown
    source_counts: dict[str, int] = {}
    for q in qs.questions:
        source_counts[q.source.value] = source_counts.get(q.source.value, 0) + 1

    console.print("\n[bold]Sources:[/bold]")
    for source, count in sorted(source_counts.items()):
        console.print(f"  {source}: {count}")


@app.command("run")
def run_forecasts(
    question_set: str | None = typer.Argument(
        None, help="Question set ID. Default: latest"
    ),
    max_tasks: int | None = typer.Option(
        None, "--max", "-m", help="Maximum tasks to forecast (for testing)"
    ),
    max_horizons: int | None = typer.Option(
        None, "--max-horizons", help="Max dataset horizons per question"
    ),
    parallel: int = typer.Option(1, "--parallel", "-p", help="Parallel workers"),
    cache_dir: str = typer.Option("./var/forecastbench", help="Cache directory"),
    output_dir: str = typer.Option("./var/forecastbench/runs", help="Output directory"),
    organization: str = typer.Option("ML4Trading", help="Organization name for submission"),
    model: str = typer.Option("AIA-Forecaster-v1", help="Model name for submission"),
) -> None:
    """Run AIA Forecaster on ForecastBench questions."""
    from aia_forecaster.agent import AIAForecaster
    from aia_forecaster.agent.forecaster import AIAForecasterConfig
    from aia_forecaster.agent.research_agent import ResearchAgent
    from aia_forecaster.agent.supervisor_agent import SupervisorAgent
    from aia_forecaster.config import load_config
    from aia_forecaster.runtime import build_llm, build_search, init_db

    config = load_config()

    # Load question set
    with ForecastBenchClient(cache_dir=cache_dir) as client:
        qs = client.load_question_set(question_set)

    adapter = ForecastBenchAdapter(qs)
    task_counts = adapter.get_task_count(max_dataset_horizons=max_horizons)
    total_tasks = min(task_counts["total_tasks"], max_tasks or float("inf"))

    console.print(f"\n[bold]Running forecasts on:[/bold] {qs.question_set}")
    console.print(f"  Tasks: {total_tasks}")
    console.print(f"  Workers: {parallel}")

    # Build forecaster
    prompts_dir = str(Path(__file__).resolve().parent.parent.parent / "prompts")
    llm = build_llm(config)
    search = build_search(config)

    def research_agent_factory() -> ResearchAgent:
        return ResearchAgent(llm=llm, search=search, prompts_dir=prompts_dir)

    supervisor = SupervisorAgent(llm=llm, search=search, prompts_dir=prompts_dir)

    forecaster_config = AIAForecasterConfig(
        num_agents=config.agents.num_agents,
        agent_max_steps=config.agents.max_steps,
        supervisor_max_queries=config.supervisor.max_queries,
        search_max_results=config.search.max_results,
        aggregation_method=config.aggregation.method.value,
        include_market_price_in_prompt=False,  # No market prices for ForecastBench
        calibration_method=config.calibration.method.value,
        platt_a=config.calibration.platt_a,
        platt_d=config.calibration.platt_d,
    )

    forecaster = AIAForecaster(
        cfg=forecaster_config,
        research_agent_factory=research_agent_factory,
        supervisor=supervisor,
    )

    db = init_db(config)

    runner = ForecastBenchRunner(
        forecaster=forecaster,
        config=forecaster_config,
        database=db,
        output_dir=output_dir,
    )

    # Run with progress bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Forecasting...", total=total_tasks)

        def on_progress(completed: int, total: int, result):
            progress.update(task, completed=completed)
            status = "[green]OK[/green]" if result.success else f"[red]{result.error}[/red]"
            progress.console.print(
                f"  {result.task.task_id}: p={result.forecast.p_yes_final:.2f} {status}"
                if result.success
                else f"  {result.task.task_id}: {status}"
            )

        results, stats = runner.run_batch(
            question_set=qs,
            max_tasks=max_tasks,
            max_dataset_horizons=max_horizons,
            parallel_workers=parallel,
            progress_callback=on_progress,
        )

    # Summary
    console.print("\n[bold]Results:[/bold]")
    console.print(f"  Completed: {stats.completed_tasks}")
    console.print(f"  Failed: {stats.failed_tasks}")
    console.print(f"  Success rate: {stats.success_rate:.1%}")
    console.print(f"  Avg duration: {stats.avg_duration_seconds:.1f}s")
    console.print(f"  Total duration: {stats.total_duration_seconds:.0f}s")

    # Generate submission
    fb_forecasts = runner.results_to_forecasts(results)

    builder = SubmissionBuilder(
        organization=organization,
        model=model,
    )
    builder.add_forecasts(fb_forecasts)
    submission = builder.build(qs)

    output_path = builder.save(submission, output_dir=output_dir)
    console.print(f"\n[green]Submission saved:[/green] {output_path}")


@app.command("validate")
def validate_submission(
    submission_file: str = typer.Argument(..., help="Path to submission JSON file"),
    cache_dir: str = typer.Option("./var/forecastbench", help="Cache directory"),
) -> None:
    """Validate a submission file before upload."""
    from aia_forecaster.benchmarks.forecastbench.submission import load_submission

    submission = load_submission(submission_file)

    # Load corresponding question set
    with ForecastBenchClient(cache_dir=cache_dir) as client:
        qs = client.load_question_set(submission.question_set)

    builder = SubmissionBuilder(
        organization=submission.organization,
        model=submission.model,
    )

    errors = builder.validate_submission(submission, qs)

    if errors:
        console.print("[red]Validation failed:[/red]")
        for error in errors:
            console.print(f"  - {error}")
        raise typer.Exit(1)
    else:
        console.print("[green]Submission is valid![/green]")

        stats = submission.coverage_stats
        console.print(f"\n  Total forecasts: {stats['total_forecasts']}")
        console.print(f"  Market coverage: {stats['market_coverage']:.1%}")
        console.print(f"  Dataset coverage: {stats['dataset_coverage']:.1%}")


if __name__ == "__main__":
    app()
