# 配对集的三个节点；由 register.sh pairs 载入（用它的 run 函数）。数字来自 results/pairs-*.summary.json。

run node add "01 · EnMAP × 哨兵二号：公开目录里有多少同日配对" --cell pairs/enmap-s2 \
  --goal "格罗宁根之外还有多少 EnMAP × 哨兵二号的近同时配对可用：荷兰及周边（东经 3.2 到 7.3 度、北纬 50.7 到 53.6 度），2022-06 到 2026-11，间隔两小时内，两景云量都不超过 20%，重叠不少于 EnMAP 一景的四分之一"
run node done "01 · EnMAP × 哨兵二号：公开目录里有多少同日配对" --baseline --metrics runs/p-s2/metrics.json \
  --code src/hsi_harmonise/pairs.py --code scripts/find_pairs.py \
  --attach "results/pairs-enmap-s2.csv:153 对的清单：两边的景号、时间差、重叠面积、云量、太阳角、站点" \
  --attach "results/pairs-enmap-s2.summary.json:检索条件、目录列了多少景、各档配对数、首选的 15 对" \
  --conclusion "54 个月里目录列出 EnMAP 808 景、哨兵二号 15288 景，配成 153 对，全部在一小时内（中位数 25 分钟），来自 29 次 EnMAP 过境、53 个站点（四分之一度格）。两景云量都不超过 5% 且重叠九成以上的有 38 对、15 个站点。格罗宁根这一对在清单里，间隔 38 分钟（按两景各自的成像时刻算；旧报告写的 48 分钟是从哨兵二号整条带的起始时刻算的）。够做按站点留出；保留" \
  --next "从 15 个干净站点里挑 5 到 8 个，下载后按站点留出，验格罗宁根的辐射调整系数搬不搬得动（节点 17）" \
  --limitations "只查了荷兰及周边；EnMAP 一次过境切成好几景、哨兵二号分幅有重叠，153 对里独立的过境只有 29 次；云量是整景的数字；下载格罗宁根以外的 EnMAP 景要 DLR 账号"


run node add "02 · EnMAP × EMIT：公开目录里有多少同日配对" --cell pairs/enmap-emit \
  --goal "两台成像光谱仪在同一天拍到同一块地的机会有多少：只查公开目录（DLR 的 STAC、NASA 的 CMR），伊比利亚到意大利北部（西经 10 度到东经 19 度、北纬 36 到 46 度），2022-08 到 2026-11，两景云量都不超过 20%，重叠不少于 EnMAP 一景的四分之一"
run node done "02 · EnMAP × EMIT：公开目录里有多少同日配对" --baseline --metrics runs/p-emit/metrics.json \
  --code src/hsi_harmonise/pairs.py --code scripts/find_pairs.py \
  --attach "results/pairs-enmap-emit.csv:63 对的清单：两边的景号、时间差、重叠面积、云量、太阳角、观测角、站点" \
  --attach "results/pairs-enmap-emit.summary.json:检索条件、目录列了多少景、各档配对数、首选的 15 对" \
  --conclusion "52 个月里目录列出 EnMAP 8246 景、EMIT 4848 景，配成 63 对，落在 57 个站点（四分之一度格）；间隔一小时内 7 对（来自 4 次 EnMAP 过境），六小时内 43 对。两景都几乎无云（不超过 5%）且重叠过半的有 27 对。最好的一对是 2023-08-07 法国南部罗讷河口，间隔 27 分钟、两景无云、重叠 99.7%。够做多站点的阶梯；保留，下载等账号" \
  --next "先下一小时内的 4 次过境（法国南部、西班牙南部、西班牙北部、葡萄牙东南），写 EMIT 读取器，跑完整阶梯" \
  --limitations "只查了一个区域；云量是整景的数字，重叠区可能更好或更差；EMIT 不过北纬 52 度以上，所以格罗宁根没有；清单是目录在 2026-12-09 的状态，EnMAP 存档还在重处理"

run node add "03 · EnMAP × DESIS：公开目录里配不出来" --cell pairs/enmap-desis \
  --goal "同样的区域、时间窗和筛选条件，在 DLR 的 STAC 目录里查 DESIS 地表反射率产品，和 EnMAP 配对"
run node done "03 · EnMAP × DESIS：公开目录里配不出来" --baseline --metrics runs/p-desis/metrics.json \
  --code src/hsi_harmonise/pairs.py --code scripts/find_pairs.py \
  --attach "results/pairs-enmap-desis.summary.json:检索条件和目录列出的景数：EnMAP 8246 景，DESIS 0 景" \
  --conclusion "0 对：52 个月里这个区域 DLR 公开目录列出的 DESIS 是 0 景（EnMAP 8246 景）。原因查到了：这个目录里的 DESIS 全球最晚一景是 2021-12-30，2022 年以后一景都没有，而 EnMAP 2022 年才开始拍，两者在公开目录里没有同期数据。这条路放弃；这个设备对要等别的数据来源" \
  --next "DLR 的目录说明把完整产品指向 EOWEB 平台（要账号），2022 年以后的景在不在那里还没核实；在那之前第三个设备对先考虑 EnMAP × PRISMA（要 ASI 账号）" \
  --limitations "只查了公开的 STAC 目录，没有查 EOWEB；成功标准里「至少三个设备对有配对清单」因此还差一个"
