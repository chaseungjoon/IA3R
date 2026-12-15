# DROID wrist-camera FK fusion 실험 보고

아래의 `outputs/` 경로는 `baseline/`에서 실행할 때 생성된다. [실행 방법](../README.md#reproduce-the-measured-runs)에서 해당 baseline을 먼저 생성한다. `data/probe/`는 당시의 로컬 조사 기록이다.

측정된 Franka joint와 DROID hand-eye calibration으로 두 공개 에피소드의 정적 접근 구간을 복원했다. FK는 두 에피소드 모두에서 no-motion control보다 held-out depth 오차가 작고 관측 overlap이 넓었다. Exterior stereo는 공통 관측 영역이 부족해 Chamfer 평가를 보류했다.

## 실험 설정

| | IRIS | CLVR |
| --- | --- | --- |
| Episode UUID | `IRIS+7dfa2da3+2023-06-05-14h-39m-50s` | `CLVR+236539bc+2023-08-06-19h-10m-50s` |
| Wrist serial과 stereo 입력 | 19824535, rectified stereo MP4 | 16787047, raw SVO1 + OpenCV rectification |
| 관측 범위와 간격 | 16–58, stride 2, 중앙 간격 0.150 s | 32–120, stride 4, 중앙 간격 0.283 s |
| 사용 / fusion / held-out | 22 / 18 / 4 | 23 / 19 / 4 |
| Held-out 인덱스 | 24, 34, 44, 54 | 48, 68, 88, 108 |
| 첫 카메라 pose 대비 최대 이동 / 회전 | 33.84 cm / 24.92° | 39.82 cm / 29.73° |
| Stereo 유효 픽셀 비율 중앙값 | 14.7% | 31.5% |
| Factory stereo baseline | 62.804 mm | 62.898 mm |
| 검증 프레임 epipolar 수직 오차 중앙값 | 1.05 px (51 matches) | 0.30 px (170 matches) |

두 구간 모두 gripper가 열린 상태로 물체에 접근하는 pre-contact 구간이다. Wrist RGB에서 물체의 위치가 유지되는 구간을 골랐다. 해상도는 눈당 640×360이고 stereo depth 범위는 0.15–2.5 m였다. 픽셀 stride 2, 5 mm voxel, 로봇 base에서 정의한 고정 tabletop AABB와 이미지 하단 27% 마스크를 적용했다. 프레임을 변환한 뒤 모든 방법에 같은 AABB를 한 번 더 적용했다. 이 단계에서 IRIS의 no-motion control은 동일한 61,855개 샘플 중 21,409개를 유지했고 FK는 61,855개를 유지했다. Gripper 가장자리나 반사면 주변에 오차가 남을 수 있다. IRIS RGB-D와 마스크 (`outputs/iris_final/figures/rgb_depth.png`), CLVR RGB-D와 마스크 (`outputs/clvr_final/figures/rgb_depth.png`)

`panda_link8`을 tip으로 사용해 `T_B_C = FK(q_measured) @ T_E_C`를 구성했다. IRIS에서 FK와 기록 Cartesian pose 간 위치 차이는 중앙값 0.0000105 mm, 최대 0.0000300 mm였고 회전 차이는 중앙값 0.00000086°, 최대 0.00000466°였다. 고정 offset으로 기록 Cartesian pose와 기록 wrist pose의 합성도 재현했다. 기록 Cartesian pose도 같은 joint를 이용한 FK로 생성되므로 이 수치는 tip·joint 순서·좌표계의 내부 검증이다. IRIS pose diagnostics (`outputs/iris_final/pose_diagnostics.json`), IRIS camera frusta와 trajectory (`outputs/iris_final/figures/pose_trajectory.png`)

원본 SVO와 HDF5의 image-received timestamp가 IRIS는 117개 중 116개, CLVR은 205개 중 204개 일치했고 선택 구간에는 drop이 없었다. IRIS에서 image-received timestamp와 capture-host 로봇 read midpoint의 절대 차이는 중앙값 16.25 ms, 최대 26.0 ms였다. SDK 방식으로 계산한 estimated exposure는 midpoint보다 중앙값 57.25 ms 앞섰다. 두 에피소드 모두 observation에 짝지어진 measured state를 사용했으며 실제 노출 시각의 pose는 별도로 검증되지 않았다. IRIS frame mapping (`outputs/iris_final/frame_selection.csv`), CLVR frame mapping (`outputs/clvr_final/frame_selection.csv`)

## Held-out 결과

4개 hold-out observation은 map에 포함하지 않았다. 모든 map을 같은 FK query pose에서 한 픽셀 반경으로 splat하고 z-buffer를 적용했다. Overlap은 관측 ROI depth가 유효한 픽셀 중 map에서 depth가 예측된 비율이다. 오차는 교집합에서 계산했다. IRIS는 관측 55,324개, CLVR은 228,662개 픽셀이 분모다.

| Episode | Map | 점/voxel | Overlap 픽셀 | Overlap | MAE / median / RMSE (mm) | 10 mm 이내 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IRIS | single | 1,570 | 11,390 | 20.6% | 9.20 / 8.36 / 12.56 | 61.5% |
| IRIS | no_motion | 6,405 | 16,492 | 29.8% | 28.72 / 15.79 / 43.30 | 31.1% |
| IRIS | **fk** | **4,219** | **25,574** | **46.2%** | **8.74 / 6.26 / 14.05** | **67.1%** |
| IRIS | recorded_pose | 4,219 | 25,574 | 46.2% | 8.74 / 6.26 / 14.05 | 67.1% |
| CLVR | single | 4,301 | 7,197 | 3.1% | 3.93 / 3.04 / 5.85 | 95.3% |
| CLVR | no_motion | 33,824 | 17,852 | 7.8% | 21.64 / 17.93 / 28.96 | 41.3% |
| CLVR | **fk** | **19,683** | **150,925** | **66.0%** | **6.75 / 3.73 / 13.62** | **85.1%** |
| CLVR | recorded_pose | 19,683 | 150,927 | 66.0% | 6.75 / 3.73 / 13.62 | 85.1% |

CLVR의 single-frame MAE는 3.93 mm로 가장 낮았지만 관측의 3.1%만 커버했다. IRIS에서도 single-frame RMSE가 FK보다 작았으며 평가 픽셀 수는 FK의 절반 이하였다. 두 에피소드에서 no-motion은 더 많은 voxel을 차지하면서 overlap과 오차 모두 악화됐다. Voxel 수는 관측 공간의 proxy이며 정합 오차에도 민감하다. IRIS metrics (`outputs/iris_final/metrics.json`), CLVR metrics (`outputs/clvr_final/metrics.json`)

연속 fusion frame의 상호 가시 영역에서 observed depth ±50 mm gate를 적용했다. 각 방향에서 60점 이상을 확보한 IRIS 17쌍, CLVR 18쌍의 symmetric unsquared nearest-neighbor distance 중앙값은 각각 2.26 mm, 1.80 mm였다. 이 수치는 가시성이 확인된 인접 관측끼리의 정합 정도다. IRIS에서 voxel을 10 mm로 키우면 FK 점 수가 4,219에서 1,090으로 줄고 같은 splat 조건의 overlap은 46.2%에서 12.0%로 떨어졌다. MAE는 9.31 mm였다. IRIS pairwise (`outputs/iris_final/pairwise_metrics.csv`), CLVR pairwise (`outputs/clvr_final/pairwise_metrics.csv`), IRIS 10 mm (`outputs/iris_10mm/metrics.json`)

## Exterior 평가와 한계

IRIS ext1은 ROI 안에 528개 voxel이 있었지만 wrist와 공통으로 관측된 voxel은 32개였다. IRIS ext2는 1,171개 중 42개였고 CLVR ext1은 1,594개 중 0개였다. 최소 60점 조건을 충족하지 않아 exterior Chamfer, precision, recall, F1은 모두 null이다. 외부 관측 위치, low-texture 및 반사 영역의 stereo 결측, 양 카메라의 extrinsic 오차가 공통 지지 영역에 영향을 줄 수 있다. Wrist 결과는 같은 calibration을 공유한 self-consistency이며 독립 metric accuracy는 남아 있는 검증 과제다. IRIS ext1 RGB-D (`outputs/iris_final/figures/reference_rgb_depth.png`), IRIS ext2 수치 (`outputs/iris_ext2/metrics.json`), CLVR ext1 RGB-D (`outputs/clvr_final/figures/reference_rgb_depth.png`)

IRIS의 optical calibration은 serial별 raw factory rays와 공개 rectified export를 같은 SVO 프레임에서 대응시켜 복원했다. Calibration 인덱스는 0, 4, 8이고 optical 검증은 12, 15에서 수행했다. 이 방법은 출고 calibration과 export rectification을 바탕으로 하며 SDK의 캡처 시 self-calibration과 별도로 측량되지는 않았다. CLVR의 SVO fallback은 이번에 검증한 SVO1 H.265 컨테이너 형식을 지원한다. IRIS calibration (`outputs/iris_final/calibration.json`), CLVR calibration (`outputs/clvr_final/calibration.json`)

초기 탐색은 총 5개 후보를 검사했다. RAIL에는 timestamp와 wrist SVO가 있었지만 물체를 돌리는 작업이었고, AUTOLab의 두 후보는 FR3였다. AUTOLab 7월 후보는 검증용 stereo calibration까지 확인했다. 본 실험은 pre-contact RGB와 공개 stereo 입력을 확인한 Panda IRIS와 CLVR을 대상으로 실행했다. Scouting manifest (`data/probe/scouting_manifest.json`)

## 재현과 시연

Ubuntu 24.04.5, Ryzen 9 9950X, Python 3.12에서 OpenCV 4 threads로 실행했다. 시작 시 디스크 845 GiB, RAM 53 GiB가 사용 가능했다. RTX 5070은 GPU 처리에 사용하지 않았다. 최초 전송 포함 실행은 IRIS 10.55 s, CLVR 13.02 s였다. 아래의 캐시 재실행은 각각 4.25 s, 5.80 s였고 peak RSS는 756, 792 MiB였다. 자동 테스트 16개가 통과했다. IRIS runtime (`outputs/iris_final/runtime.json`), CLVR runtime (`outputs/clvr_final/runtime.json`), [소스 및 데이터 provenance](SOURCES.md)

```bash
bash scripts/bootstrap.sh
uv run pytest -q
bash scripts/run_experiment.sh --output outputs/iris_final

uv run droid-fusion run --config configs/default.yaml \
  --episode-uri gs://gresearch/robotics/droid_raw/1.0.1/CLVR/success/2023-08-06/Sun_Aug__6_19:10:50_2023 \
  --start-frame 32 --end-frame 120 --stride 4 --output outputs/clvr_final
```

미팅에서는 IRIS의 고정 시점 비교 (`outputs/iris_final/figures/fusion_comparison.png`)와 점 색상으로 본 누적 프레임 (`outputs/iris_final/figures/fusion_frame_colors.png`), CLVR의 held-out overlap과 오차 (`outputs/clvr_final/figures/evaluation.png`)를 먼저 보여주면 된다. 전체 누적 과정은 IRIS progressive fusion (`outputs/iris_final/figures/progressive_fusion.png`), 3D 시연은 IRIS FK PLY (`outputs/iris_final/clouds/fk.ply`)와 CLVR FK PLY (`outputs/clvr_final/clouds/fk.ply`)에서 확인할 수 있다.

다음 실험은 textured tabletop과 측량한 평면 또는 known-size target을 wrist와 exterior 양쪽에서 동시에 관측하고, static hold와 moving sweep을 함께 기록하는 것이다. 동일한 ROI에서 independent depth reference의 공통 지지 영역을 확보하면 stereo scale, hand-eye, capture timing의 영향을 분리해 비교할 수 있다.
