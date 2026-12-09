#!/usr/bin/env bash
# 「多设备高光谱数据怎么对齐」研究空间登记脚本。每条命令都能原样重跑。
# 先跑 python prep.py … 准备派生物（指标、图、划分、代码、配对清单）；原始影像不拷、不传。
# 用法：HD="<hd 命令>" HYPERDATA_HOME=<登录过的目录> bash register.sh [apply|ladder|represent|densify|pairs|plan|all]
set -euo pipefail
cd "$(dirname "$0")"
HD=${HD:-hd}
what=${1:-all}
run() { echo "+ hd research $*" >&2; $HD research "$@"; }
want() { [ "$what" = all ] || [ "$what" = "$1" ]; }

if want apply; then
  run apply
fi

if want pairs; then
  # shellcheck disable=SC1091
  source ./pairs-nodes.sh
fi

if want ladder; then
  run node add "04 · 什么都不做差多少：原样直接比" --cell geometric/enmap-s2 \
    --goal "用产品自带的坐标、最近邻取像元、按波段中心插值，把 EnMAP 和同一天的哨兵二号逐像元直接比，作为整条阶梯的起点"
  run node done "04 · 什么都不做差多少：原样直接比" --baseline --metrics runs/g0/metrics.json \
    --figure "figures/ladder.png:左：四级的跨设备 RMSE（灰色是本节点）；中：逐波段；右：从完整流程里拿掉一项修正，RMSE 涨多少" \
    --figure "figures/quicklooks.png:同一天（2022-08-10）格罗宁根的 EnMAP 与哨兵二号快视图，间隔 38 分钟" \
    --code src/hsi_harmonise/ladder.py --code scripts/run_ladder.py \
    --attach "results/ladder_per_band.csv:每个配置、每个波段的偏差、RMSE、R²" \
    --conclusion "12 个公共波段平均 RMSE 0.0382（554122 个陆地晴空像元，5 折分块，每折都当留出数据评），光谱角 5.32°；红边到短波红外最差（B07、B08、B8A 约 0.054）。保留作对照" \
    --next "先看几何：错位和像元范围" --limitations "只有一景、一个站点、一个日期；分块留出的块共用同一次大气和观测几何"

  run node add "05 · 几何对齐：亚像元配准，按像元范围聚合" --parent "04 · 什么都不做差多少：原样直接比" --cell geometric/enmap-s2 \
    --goal "差异里有多少来自错位和像元范围不同：在 B8A 上估整体位移并改 EnMAP 的地理参考，哨兵二号按 EnMAP 像元范围求平均；EnMAP 本身不重采样"
  run node done "05 · 几何对齐：亚像元配准，按像元范围聚合" --metrics runs/g1/metrics.json \
    --figure "figures/ladder.png:蓝色是本节点：RMSE 从 0.0382 降到 0.0214；右图里拿掉配准涨 0.0100、拿掉按像元聚合涨 0.0059" \
    --figure "figures/ladder_shifts.png:128 像元小块上估的局部位移：配准前中位数 0.99 像元，配准后 0.10 像元，各块之间的离散 0.07 像元" \
    --code src/hsi_harmonise/ladder.py --code src/hsi_harmonise/harmonise.py --code scripts/run_ladder.py \
    --attach "results/ladder.json:位移估计、各配置指标、局部位移统计、分地物结果" \
    --conclusion "估出位移 −0.90 / −0.35 像元（27 m / 10.5 m）；RMSE 0.0382 → 0.0214（降 44%，同一批 554122 个像元），光谱角 5.32° → 3.14°，偏差几乎不变（0.0112 → 0.0110）。配准后 23 个小块的局部位移中位数 0.10 像元，一个整体平移就够。接纳" \
    --next "看光谱：按响应函数卷积比按波段中心插值好多少" --limitations "只有一景；局部位移只有 23 个小块，估计器分辨率 0.05 像元；没有处理两台设备点扩散函数的差别"

  run node add "06 · 光谱这一级的参照：按波段中心插值" --parent "05 · 几何对齐：亚像元配准，按像元范围聚合" --cell spectral/enmap-s2 \
    --goal "光谱这一级的基线：几何已对齐，EnMAP 只按哨兵二号波段中心线性插值，不管波段宽度和形状（数字同节点 05）"
  run node done "06 · 光谱这一级的参照：按波段中心插值" --baseline --metrics runs/s0/metrics.json \
    --figure "figures/ladder.png:蓝色（几何）就是这一格的基线" \
    --code src/hsi_harmonise/ladder.py --code scripts/run_ladder.py \
    --conclusion "RMSE 0.0214、光谱角 3.14°、偏差 0.0110（554122 个像元，同一划分）。保留作这一格的基线" \
    --limitations "和节点 05 是同一次计算，在这里重登记只为给光谱这一格一个参照"

  run node add "07 · 光谱对齐：按响应函数卷积" --parent "06 · 光谱这一级的参照：按波段中心插值" --cell spectral/enmap-s2 \
    --goal "把 EnMAP 按哨兵二号 B 星实测的响应函数卷积成 12 个波段，看比按中心插值好多少"
  run node done "07 · 光谱对齐：按响应函数卷积" --metrics runs/s1/metrics.json \
    --figure "figures/ladder.png:绿色是本节点：RMSE 不降反升 0.0011，红边（B05、B06）和短波红外（B11、B12）变差；右图里拿掉这一项只差 0.0001" \
    --code src/hsi_harmonise/ladder.py --code src/hsi_harmonise/srf.py --code scripts/run_ladder.py \
    --attach "results/ladder_per_band.csv:逐波段对照：卷积后 B06 偏差 0.010 → 0.019、B12 0.009 → 0.018，R² 略升" \
    --conclusion "RMSE 0.0214 → 0.0225（升 0.0011，约等于一折的标准差 0.0010），光谱角 3.14° → 3.20°；偏差 0.0110 → 0.0127。卷积后和哨兵二号的相关略好（B12 的 R² 0.952 → 0.960），但两套产品的整体偏移更大了。辐射调整之后用不用响应函数几乎一样（0.0168 对 0.0169）。这一对上光谱这一级没有带来改善；保留，辐射那一级在它上面做" \
    --next "这一级真正的检验要等两台成像光谱仪的配对（EnMAP × EMIT）：窄波段、吸收带边缘" --limitations "哨兵二号波段宽、落在光谱平滑处，这一对分不清光谱对齐的作用；只有一景"

  run node add "08 · 辐射这一级的参照：不调整" --parent "07 · 光谱对齐：按响应函数卷积" --cell radiometric/enmap-s2 \
    --goal "辐射这一级的基线：几何、光谱已对齐，不做任何辐射调整（数字同节点 07）"
  run node done "08 · 辐射这一级的参照：不调整" --baseline --metrics runs/r0/metrics.json \
    --figure "figures/ladder.png:绿色（光谱）就是这一格的基线" \
    --code src/hsi_harmonise/ladder.py --code scripts/run_ladder.py \
    --conclusion "RMSE 0.0225、偏差 0.0127：哨兵二号整体偏亮，12 个波段里 11 个为正（554122 个像元，同一划分）。保留作这一格的基线" \
    --limitations "和节点 07 是同一次计算，在这里重登记只为给辐射这一格一个参照"

  run node add "09 · 辐射对齐：逐波段线性调整，留出块上评" --parent "08 · 辐射这一级的参照：不调整" --cell radiometric/enmap-s2 \
    --goal "两套地表反射率产品之间的系统偏差能不能用逐波段的增益和偏移消掉：在四折上拟合，在第五折上评，轮五次"
  run node done "09 · 辐射对齐：逐波段线性调整，留出块上评" --metrics runs/r1/metrics.json \
    --figure "figures/ladder.png:红色是本节点：RMSE 0.0225 → 0.0168；剩下的误差 B09（0.029）和 B08（0.025）最大" \
    --code src/hsi_harmonise/ladder.py --code scripts/run_ladder.py \
    --attach "results/ladder_per_band.csv:每个波段拟合出的斜率和截距（五折平均）" \
    --conclusion "RMSE 0.0225 → 0.0168（降 25%，554122 个像元，调整系数没见过被评的块），偏差降到 0，光谱角 3.20° → 2.23°。斜率从 0.80（B01）到 1.07（B12），截距 0.007–0.047。植被 0.0155、裸土 0.0180。接纳为这一对的现役做法" \
    --next "剩下的 0.017 是传感器噪声上界（0.0012）的十几倍，要查点扩散函数和 38 分钟内的光照变化；系数换站点是否成立要多站点配对" \
    --limitations "只有一景：系数换个站点、换个日期是否成立没验；调整把两条大气校正链的差别一并吸收，没有归因；分块留出的块共用同一次大气"
fi

if want represent; then
  run node add "10 · 原样数据进大模型：DOFA 同地检索" --cell represent/enmap-s2 \
    --goal "不做任何对齐，两台设备的同一块地在 DOFA 的嵌入里能不能互相找回：246 个 224 像元地块（6.7 km，步长 960 m）"
  run node done "10 · 原样数据进大模型：DOFA 同地检索" --baseline --metrics runs/f0/metrics.json \
    --figure "figures/fm_ladder.png:左：同一套 12 个波段，沿阶梯四级的检索命中率（蓝：原始嵌入；橙：减去各设备均值）；右：波段配置不同（169 个 CHIME 规格波段对 12 个）" \
    --code src/hsi_harmonise/fm.py --code scripts/run_fm_ladder.py \
    --attach "results/fm_ladder.json:每一级的检索命中率、匹配与不匹配的余弦相似度、设备间偏移" \
    --conclusion "同一套波段、原始嵌入：246 个地块里只有 33% 找回同一处（随机是 0.4%）；减去各设备的均值嵌入后 91%。波段配置不同时 0.8%，等于随机。保留作基线" \
    --next "沿阶梯逐级重跑" --limitations "一个模型（DOFA ViT-B）、一景；相邻地块重叠 86%，检索比不重叠时难"

  run node add "11 · 几何对齐后再进 DOFA" --parent "10 · 原样数据进大模型：DOFA 同地检索" --cell represent/enmap-s2 \
    --goal "配准和按像元聚合之后，原始嵌入的检索能到多少"
  run node done "11 · 几何对齐后再进 DOFA" --metrics runs/f1/metrics.json \
    --figure "figures/fm_ladder.png:左图第二组：原始嵌入 33% → 64%；右图：波段配置不同，配准前后都在随机水平" \
    --code src/hsi_harmonise/fm.py --code scripts/run_fm_ladder.py \
    --conclusion "原始嵌入检索 33% → 64%（246 个地块），去均值后 91% → 95%；设备间偏移从设备内离散的 0.61 倍降到 0.39 倍。波段配置不同时仍是 1.6%，和配准无关。接纳" \
    --limitations "一个模型、一景"

  run node add "12 · 光谱对齐后再进 DOFA" --parent "11 · 几何对齐后再进 DOFA" --cell represent/enmap-s2 \
    --goal "输入从按中心插值换成按响应函数卷积，检索变不变"
  run node done "12 · 光谱对齐后再进 DOFA" --metrics runs/f2/metrics.json \
    --figure "figures/fm_ladder.png:左图第三组：64% → 65%，基本不变" \
    --code src/hsi_harmonise/fm.py --code scripts/run_fm_ladder.py \
    --conclusion "原始嵌入检索 64% → 65%（246 个地块），在一两个地块的出入以内；和阶梯上这一级 RMSE 不降是同一个现象。保留" \
    --limitations "一个模型、一景；这一对分不清光谱对齐的作用"

  run node add "13 · 辐射对齐后再进 DOFA" --parent "12 · 光谱对齐后再进 DOFA" --cell represent/enmap-s2 \
    --goal "逐波段线性调整（每个像元用没见过它的四折拟合的系数）之后，不做任何特征空间处理能不能认出同一处"
  run node done "13 · 辐射对齐后再进 DOFA" --metrics runs/f3/metrics.json \
    --figure "figures/fm_ladder.png:左图第四组：原始嵌入 65% → 97%，和去均值后的 100% 只差 3 个百分点" \
    --code src/hsi_harmonise/fm.py --code scripts/run_fm_ladder.py --code src/hsi_harmonise/ladder.py \
    --conclusion "原始嵌入检索 65% → 97%（246 个地块里 238 个），去均值后 99.6%；设备间偏移降到设备内离散的 0.19 倍。在输入上做对齐，起到了在特征空间减设备均值的作用，而且不需要事先知道数据来自哪台设备。接纳" \
    --next "换别的大模型（SpectralEarth 的 ViT、Panopticon、HyperSIGMA）；波段配置不同的情形要先把两边换到公共波段再比" \
    --limitations "一个模型、一景；辐射调整的系数来自同一景的其它块；波段配置不同时仍在随机水平，这一级没有解决它"
fi

if want densify; then
  run node add "14 · 宽波段能还原窄波段吗：PLS 线性基线" --cell densify/enmap-s2 \
    --goal "对齐之后的一种用法：用哨兵二号 12 个波段还原 169 个 CHIME 规格波段，线性基线（PLS，5 成员自助集成），分块 5 折"
  run node done "14 · 宽波段能还原窄波段吗：PLS 线性基线" --baseline --metrics runs/d1/metrics.json \
    --figure "figures/fusion_cv.png:分块交叉验证的逐波段留出 RMSE：蓝点是 PLS（本节点），橙点是 MLP（节点 15）" \
    --code src/hsi_harmonise/fusion.py --code scripts/run_fusion.py \
    --conclusion "留出 200000 个像元（5 折各 40000）上 RMSE 0.0184、光谱角 6.7°；集成离散度的 2σ 覆盖率只有 4%。保留作基线" \
    --limitations "原设计的结果原样搬来，没有重跑；只有一景、一个划分种子"

  run node add "15 · 非线性有用吗：MLP 集成" --parent "14 · 宽波段能还原窄波段吗：PLS 线性基线" --cell densify/enmap-s2 \
    --goal "非线性映射能不能把光谱形状还原得更好：MLP 3 成员（2×128），同一划分"
  run node done "15 · 非线性有用吗：MLP 集成" --metrics runs/d2/metrics.json \
    --figure "figures/fusion_cv.png:橙点是 MLP（本节点）；误差最大在 750–1300 nm 近红外平台" \
    --figure "figures/dense_series.png:用 MLP 把一个作物像元 2022 年的晴空哨兵二号日期补成成像光谱序列；虚线是同日 EnMAP 实测" \
    --code src/hsi_harmonise/fusion.py --code scripts/run_fusion.py \
    --conclusion "RMSE 0.0184 → 0.0151（降 18%，同一划分、同样 200000 个留出像元），光谱角 6.7° → 3.2°；2σ 覆盖率 51%，仍然低估。接纳" \
    --limitations "原设计的结果原样搬来，没有重跑；只有一景"

  run node add "16 · 不确定度可信吗：留出块上重校准" --parent "15 · 非线性有用吗：MLP 集成" --cell densify/enmap-s2 \
    --goal "集成离散度低估真实误差多少倍：在留出块上求一个全局放大系数，使 2σ 覆盖率到 95%"
  run node done "16 · 不确定度可信吗：留出块上重校准" --metrics runs/d3/metrics.json \
    --figure "figures/dense_series.png:灰带是乘上全局放大系数后的 ±2σ" \
    --code src/hsi_harmonise/fusion.py --code scripts/run_fusion.py \
    --conclusion "集成离散度低估真实误差 6.4 倍；乘全局系数后 2σ 覆盖率到 95%（200000 个留出像元），RMSE 不变（0.0151）。接纳" \
    --limitations "原设计的结果原样搬来；系数在同一批留出像元上求、也在上面量覆盖率，偏乐观"
fi

if want plan; then
  run node add "17 · 换站点系数还成立吗：多站点 EnMAP × 哨兵二号，按站点留出" --parent "09 · 辐射对齐：逐波段线性调整，留出块上评" --cell radiometric/enmap-s2 --plan \
    --goal "格罗宁根拟合的逐波段系数搬到别的站点、别的日期还管不管用：从配对清单里取荷兰境内间隔一小时内的配对，按站点留出"
  run node add "18 · 剩下的 0.017 是什么：点扩散函数和 38 分钟的光照变化" --parent "09 · 辐射对齐：逐波段线性调整，留出块上评" --cell radiometric/enmap-s2 --plan \
    --goal "把哨兵二号按 EnMAP 的点扩散函数（而不是方形像元）聚合，残差降多少；残差和太阳高度角变化、坡向有没有关系"
  run node add "19 · 换别的大模型：SpectralEarth ViT、Panopticon、HyperSIGMA" --parent "13 · 辐射对齐后再进 DOFA" --cell represent/enmap-s2 --plan \
    --goal "DOFA 上看到的两件事（输入对齐顶替特征空间去均值；波段配置不同就认不出）在别的模型上是否成立"
  run node add "20 · 两台成像光谱仪的头一对：EnMAP × EMIT 跑完整阶梯" --cell geometric/enmap-emit --plan \
    --goal "光谱对齐这一级在窄波段、吸收带边缘到底值多少；30 m 对 60 m 的像元范围聚合。数据要 NASA Earthdata 和 DLR 账号"
fi
