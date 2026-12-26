"""Draw the general IA3R architecture sketch for the meeting report."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402


def draw(path):
    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Apple SD Gothic Neo"]
    fig, ax = plt.subplots(figsize=(12.4, 4.5), layout="constrained")
    ax.set(xlim=(0, 12.4), ylim=(0, 4.5))
    ax.axis("off")
    ink, muted, line = "#152a3a", "#435765", "#526978"
    blue, green, yellow = "#eef5fa", "#eaf4ef", "#fbf3dd"

    def block(x, y, width, height, title, description, color):
        ax.add_patch(
            FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.02,rounding_size=.09", fc=color, ec=line, lw=1)
        )
        ax.text(x + 0.18, y + height - 0.29, title, fontsize=12, weight="bold", color=ink, va="top")
        ax.text(x + 0.18, y + height - 0.62, description, fontsize=9.5, color=muted, va="top", linespacing=1.5)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=line, lw=1.1))

    block(0.2, 2.91, 2.42, 1.23, "센서 관측", "RGB-D, 카메라 자세\n로봇 상태", blue)
    block(0.2, 1.20, 2.42, 1.23, "행동 단서", "목표 pose, 계획 경로\n또는 예상 접촉 영역", green)
    block(3.25, 2.91, 2.56, 1.23, "3D 관측 정합", "공통 좌표계에 누적하고\n관측된 공간을 갱신", blue)
    block(3.25, 1.20, 2.56, 1.23, "공간별 중요도", "행동 단서를 관측과 연결해\n정밀도가 필요한 영역 산정", green)
    block(6.46, 2.05, 2.54, 1.23, "해상도 배분", "저장 예산 안에서 중요한\n공간에 더 높은 해상도 배정", yellow)
    block(9.65, 2.05, 2.54, 1.23, "다중 해상도 3D 표현", "관심 영역은 촘촘하게,\n나머지 공간은 성기게 저장", yellow)

    arrow((2.62, 3.52), (3.25, 3.52))
    arrow((2.62, 1.81), (3.25, 1.81))
    arrow((4.53, 2.91), (4.53, 2.43))
    arrow((5.81, 3.52), (6.46, 2.94))
    arrow((5.81, 1.81), (6.46, 2.38))
    arrow((9.00, 2.67), (9.65, 2.67))
    arrow((10.92, 2.05), (10.92, 1.15))
    ax.text(10.92, 0.97, "표면·접촉·이동 여유 질의", ha="center", va="top", color=ink, fontsize=11, weight="bold")
    ax.text(10.92, 0.63, "계획 및 제어에서 사용", ha="center", va="top", color=muted, fontsize=9.5)

    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
