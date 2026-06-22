from __future__ import annotations

import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_csv_path() -> Path:
    return _project_root() / "data" / "table" / "WorldCupMatches.csv"


def _default_charts_dir() -> Path:
    charts_dir = _project_root() / "outputs" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    return charts_dir


@lru_cache(maxsize=1)
def load_worldcup_matches(csv_path: str | None = None) -> pd.DataFrame:
    """
    Carga y normaliza la tabla de partidos del mundial.
    """
    path = Path(csv_path) if csv_path else _default_csv_path()
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de partidos: {path}")

    df = pd.read_csv(path).copy()
    df["Attendance"] = pd.to_numeric(df["Attendance"], errors="coerce")
    df["HomeTeamGoals"] = pd.to_numeric(df["HomeTeamGoals"], errors="coerce").fillna(0)
    df["AwayTeamGoals"] = pd.to_numeric(df["AwayTeamGoals"], errors="coerce").fillna(0)
    df["TotalGoals"] = df["HomeTeamGoals"] + df["AwayTeamGoals"]
    return df


def matches_by_year(year: int, csv_path: str | None = None) -> str:
    """
    Devuelve un resumen de partidos y goles para un anio.
    """
    df = load_worldcup_matches(csv_path)
    data = df[df["Year"] == year]
    if data.empty:
        return f"No hay partidos para el anio {year}."

    goals = int(data["TotalGoals"].sum())
    return f"Anio {year}: {len(data)} partidos, {goals} goles totales."


def top_attendance(n: int = 5, csv_path: str | None = None) -> str:
    """
    Lista los partidos con mayor asistencia.
    """
    if n <= 0:
        return "El valor de n debe ser mayor que 0."

    df = load_worldcup_matches(csv_path)
    top = (
        df.dropna(subset=["Attendance"])
        .sort_values("Attendance", ascending=False)
        .head(n)
    )
    if top.empty:
        return "No hay datos de asistencia disponibles."

    lines: list[str] = []
    for _, row in top.iterrows():
        lines.append(
            f"{int(row['Year'])}: "
            f"{row['HomeTeamName']} {int(row['HomeTeamGoals'])}-{int(row['AwayTeamGoals'])} {row['AwayTeamName']} "
            f"| Attendance={int(row['Attendance'])}"
        )
    return "\n".join(lines)


def avg_goals_by_stage(stage_keyword: str, csv_path: str | None = None) -> str:
    """
    Promedio de goles para etapas cuyo nombre contiene stage_keyword.
    """
    keyword = (stage_keyword or "").strip()
    if not keyword:
        return "Debes enviar una palabra clave para filtrar por etapa."

    df = load_worldcup_matches(csv_path)
    data = df[df["Stage"].str.contains(keyword, case=False, na=False)]
    if data.empty:
        return f"No encontre etapas con '{keyword}'."

    return f"Promedio de goles en '{keyword}': {data['TotalGoals'].mean():.2f}"




# ---------------------------------------------------------------------------
# Gráficas — helpers internos compartidos
# ---------------------------------------------------------------------------

def _setup_fig():
    """Crea figura y axes con el estilo oscuro comun."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")
    return fig, ax, plt


def _save_fig(fig, ax, plt, plot_title: str, fname: str, output_dir=None) -> str:
    """Aplica estilo comun, guarda el PNG y cierra la figura."""
    ax.set_title(plot_title, color="white", fontsize=14, fontweight="bold", pad=15)
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444")
    ax.spines["bottom"].set_color("#444")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    plt.tight_layout()

    charts_dir = Path(output_dir) if output_dir else _default_charts_dir()
    charts_dir.mkdir(parents=True, exist_ok=True)
    output_path = charts_dir / fname
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return f"Grafica guardada en: {output_path}"


def _timestamp() -> str:
    import datetime
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# Gráficas — helper interno genérico y wrappers reutilizables
# ---------------------------------------------------------------------------

def _generate_generic_chart(
    x_values,
    y_values,
    plot_title: str,
    fname: str,
    chart_kind: str = "barh",
    x_label: str = "",
    y_label: str = "",
    color: str = "#e94560",
    bar_label_fmt: str | None = None,
    output_dir=None,
    rotate_x: bool = False,
) -> str:
    fig, ax, plt = _setup_fig()
    
    if chart_kind == "barh":
        bars = ax.barh(x_values, y_values, color=color, edgecolor="#0f3460")
        if bar_label_fmt:
            fontsize = 10 if "." in bar_label_fmt else 9
            ax.bar_label(bars, fmt=bar_label_fmt, color="white", padding=4, fontsize=fontsize)
    else:
        bars = ax.bar(x_values, y_values, color=color, edgecolor="#0f3460", width=0.6)
        if bar_label_fmt:
            ax.bar_label(bars, fmt=bar_label_fmt, color="white", padding=4, fontsize=9)
            
    if x_label:
        ax.set_xlabel(x_label, color="white")
    if y_label:
        ax.set_ylabel(y_label, color="white")
        
    if rotate_x:
        plt.xticks(rotation=45, ha="right", color="white", fontsize=9)
        
    return _save_fig(fig, ax, plt, plot_title, fname, output_dir)


def chart_top_scorers(top_n: int = 10, title: str = "", year: int | None = None, output_dir=None, csv_path=None) -> str:
    """Top N equipos por goles acumulados. Si se pasa year, filtra por ese mundial."""
    title = str(title) if title and not isinstance(title, str) else (title or "")
    top_n = int(top_n) if top_n else 10
    df = load_worldcup_matches(csv_path)
    if year:
        df = df[df["Year"] == int(year)]
        if df.empty:
            return f"No hay datos para el mundial de {year}."
            
    home = df.groupby("HomeTeamName")["HomeTeamGoals"].sum()
    away = df.groupby("AwayTeamName")["AwayTeamGoals"].sum()
    total = home.add(away, fill_value=0).sort_values(ascending=False).head(top_n)
    
    year_str = f" - Mundial {year}" if year else ""
    return _generate_generic_chart(
        x_values=total.index[::-1],
        y_values=total.values[::-1],
        plot_title=title or f"Top {top_n} Mayores Goleadores{year_str}",
        fname=f"goleadores_top{top_n}_{year or 'all'}_{_timestamp()}.png",
        chart_kind="barh",
        x_label="Goles Totales",
        color="#e94560",
        bar_label_fmt="%d",
        output_dir=output_dir,
    )


def chart_top_attendance(top_n: int = 10, title: str = "", output_dir=None, csv_path=None) -> str:
    """Top N partidos con mayor asistencia de publico."""
    title = str(title) if title and not isinstance(title, str) else (title or "")
    top_n = int(top_n) if top_n else 10
    df = load_worldcup_matches(csv_path)
    top = df.dropna(subset=["Attendance"]).sort_values("Attendance", ascending=False).head(top_n)
    labels = [f"{int(r['Year'])}: {r['HomeTeamName']} vs {r['AwayTeamName']}" for _, r in top.iterrows()]
    
    return _generate_generic_chart(
        x_values=labels[::-1],
        y_values=top["Attendance"].values[::-1],
        plot_title=title or f"Top {top_n} Partidos con Mayor Asistencia",
        fname=f"asistencia_top{top_n}_{_timestamp()}.png",
        chart_kind="barh",
        x_label="Asistencia",
        color="#4ecdc4",
        bar_label_fmt="%d",
        output_dir=output_dir,
    )


def chart_goals_by_year(title: str = "", output_dir=None, csv_path=None) -> str:
    """Goles totales por anio de mundial (serie historica)."""
    title = str(title) if title and not isinstance(title, str) else (title or "")
    df = load_worldcup_matches(csv_path)
    by_year = df.groupby("Year")["TotalGoals"].sum().sort_index()
    
    return _generate_generic_chart(
        x_values=by_year.index.astype(str),
        y_values=by_year.values,
        plot_title=title or "Goles Totales por Anio de Mundial",
        fname=f"goles_anio_{_timestamp()}.png",
        chart_kind="bar",
        x_label="Anio",
        y_label="Goles Totales",
        color="#e94560",
        output_dir=output_dir,
        rotate_x=True,
    )


def chart_goals_by_stage(top_n: int = 10, title: str = "", output_dir=None, csv_path=None) -> str:
    """Promedio de goles por etapa del mundial (Group, Quarter-final, Final, etc.)."""
    title = str(title) if title and not isinstance(title, str) else (title or "")
    top_n = int(top_n) if top_n else 10
    df = load_worldcup_matches(csv_path)
    by_stage = df.groupby("Stage")["TotalGoals"].mean().sort_values(ascending=False).head(top_n)
    
    return _generate_generic_chart(
        x_values=by_stage.index[::-1],
        y_values=by_stage.values[::-1],
        plot_title=title or "Promedio de Goles por Etapa del Mundial",
        fname=f"goles_etapa_{_timestamp()}.png",
        chart_kind="barh",
        x_label="Promedio de Goles",
        color="#a8e6cf",
        bar_label_fmt="%.2f",
        output_dir=output_dir,
    )



# ---------------------------------------------------------------------------
# Registro de tools (LangChain)
# ---------------------------------------------------------------------------

def get_worldcup_tools():
    """
    Retorna versiones decoradas como tools de LangChain.

    Si LangChain no esta instalado, retorna funciones Python normales.
    """
    try:
        from langchain_core.tools import tool
    except Exception:
        return [
            matches_by_year, top_attendance, avg_goals_by_stage,
            chart_top_scorers, chart_top_attendance, chart_goals_by_year, chart_goals_by_stage,
        ]

    @tool
    def matches_by_year_tool(year: int) -> str:
        """Devuelve resumen de partidos para un anio del Mundial."""
        return matches_by_year(year)

    @tool
    def top_attendance_tool(n: int = 5) -> str:
        """Lista los partidos con mayor asistencia."""
        return top_attendance(n)

    @tool
    def avg_goals_by_stage_tool(stage_keyword: str) -> str:
        """Promedio de goles para etapas que contienen una palabra clave."""
        return avg_goals_by_stage(stage_keyword)

    @tool
    def chart_top_scorers_tool(top_n: int = 10, title: str = "", year: int | None = None) -> str:
        """
        Genera y guarda una grafica de barras con los equipos que mas goles
        anotaron. Puede filtrar por un anio especifico de mundial.
        Usala cuando el usuario pida 'grafica de goleadores', 'mayores goleadores',
        'equipos que mas goles metieron', o 'goleadores del mundial XXXX'.
        Parametros: top_n (cuantos mostrar), year (anio del mundial, opcional), title (titulo, opcional).
        """
        return chart_top_scorers(top_n=top_n, title=title, year=year)

    @tool
    def chart_top_attendance_tool(top_n: int = 10, title: str = "") -> str:
        """
        Genera y guarda una grafica con los partidos de mayor asistencia de publico.
        Usala cuando el usuario pida 'grafica de asistencia', 'partidos mas vistos', etc.
        """
        return chart_top_attendance(top_n=top_n, title=title)

    @tool
    def chart_goals_by_year_tool(title: str = "") -> str:
        """
        Genera y guarda una grafica con los goles totales por anio de mundial.
        Usala cuando el usuario pida 'grafica de goles por anio', 'evolucion de goles', etc.
        """
        return chart_goals_by_year(title=title)

    @tool
    def chart_goals_by_stage_tool(top_n: int = 10, title: str = "") -> str:
        """
        Genera y guarda una grafica con el promedio de goles por etapa del Mundial
        (fase de grupos, cuartos, semifinal, final, etc.).
        Usala cuando el usuario pida 'grafica por etapa', 'goles en la final', etc.
        """
        return chart_goals_by_stage(top_n=top_n, title=title)

    return [
        matches_by_year_tool,
        top_attendance_tool,
        avg_goals_by_stage_tool,
        chart_top_scorers_tool,
        chart_top_attendance_tool,
        chart_goals_by_year_tool,
        chart_goals_by_stage_tool,
    ]

