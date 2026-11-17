# C锛氭丁鎵囧彂鍔ㄦ満鍓╀綑瀵垮懡棰勬祴

璐熻矗浜猴細鎴愬憳 4 锝?鍒嗘敮锛歚feat/c-engine`

## 浠诲姟

- 杈撳叆锛歚inputs.settings`锛? 椤硅繍琛岃缃級+ `inputs.sensors`锛?1 椤逛紶鎰熷櫒锛?- 杈撳嚭锛氬墿浣欏惊鐜暟锛岄潪璐?- 涓绘寚鏍囷細RMSE锛涜緟鍔╋細MAE銆丯ASA 闈炲绉拌宸垎鏁帮紝瓒婁綆瓒婂ソ
- 瀹樻柟鍩虹嚎锛歊MSE **52.87** 寰幆锛孧AE **38.90** 寰幆

## 鏁版嵁

- 璁粌锛歚绔炶禌璁粌鍖?cpu-c-guide-20261110-v1/public/train.jsonl`锛?13,089 鏉★級
- 楠岃瘉锛歚public/validation.jsonl`锛?3,049 鏉★級
- 瑕嗙洊 FD001鈥揊D004锛屽繀椤绘寜**鏁村彴鍙戝姩鏈?*闅旂
- 棰勬祴鏃跺彧鑳戒娇鐢ㄥ綋鍓嶅強杩囧幓鐨勫惊鐜紝涓嶈兘浣跨敤鏈潵寰幆

## 鍒濆鍖栨湰鐩綍

```bash
cp -r 绔炶禌璁粌鍖?cpu-c-guide-20261110-v1/baselines tasks/c-engine/baselines
python3 scripts/check_adapter.py c-engine
```

## 瀹為獙璁板綍锛?026-11-16锛涜缁?`public/train`锛屾寚鏍?`public/validation`锛?
| 瀹為獙 | 閰嶇疆 | 绱 epoch | RMSE | MAE | NASA 鍒嗘暟 | 缁撹 |
| --- | --- | --- | --- | --- | --- | --- |
| 瀹樻柟鍩虹嚎 | 瀹樻柟 checkpoint | 15 | 52.869 | 38.900 | 252,655 | 澶嶇幇閫氳繃 |
| 闀胯缁?| lr=0.001 脳 200 | 215 | **51.004** | 36.780 | 175,248 | RMSE 鏈€浼橈紙-3.5%锛夛紝浣?FD003 鍑虹幇涓ラ噸楂樹及 |
| **涓绘帹** | **lr=0.001 脳 100** | **115** | **51.074** | **36.685** | **165,117** | **RMSE -3.4%锛孨ASA -34.7%锛屾渶绋?* |
| batch 璋冨皬 | lr=0.001 脳 60锛宐atch=64 | 75 | 51.282 | 37.197 | **142,927** | **NASA 鏈€浼橈紙-43.4%锛?* |
| 浣庡涔犵巼 | lr=0.0005 脳 60 | 75 | 51.879 | 37.697 | 206,591 | 鏃犳槑鏄句紭鍔?|
| 闈炲绉版崯澶?| `1+0.5路1[楂樹及]` | 30 | 53.006 | 37.246 | 462,044 | 澶辫触锛氬帇浣庨娴嬧啋浣庝及鐖嗙偢 |
| 闈炲绉版崯澶?| `1+1.0路1[楂樹及]` | 30 | 54.234 | 37.442 | 768,419 | 鏇村樊锛屾柟鍚戜笉鎴愮珛 |
| 灏鹃儴鍔犳潈 | RUL鈮?00 鏉冮噸 2 | 115 | 52.184 | 38.814 | 175,457 | 鏃犲鐩婏細涓嶅鏅€氶暱璁?|
| FD004 鍔犳潈 | 脳2 | 115 | 51.384 | 37.089 | 160,506 | 鏃犳樉钁楁敹鐩?|

瀹屾暣 19 缁勮 `analysis/results.md`锛涢€愬尯闂磋宸垎鏋愯 `analysis/error-analysis.md`銆?
## 鍏抽敭缁撹

1. 涓绘寚鏍?RMSE 鏈€浼橈細`lr=0.001` 鍐嶈 200 epoch锛堢疮璁?215锛夆啋 52.869 鈫?**51.004**锛?3.5%锛夛紱
   鍐嶈 100 epoch锛堢疮璁?115锛夆啋 **51.074**锛?3.4%锛夈€備袱鑰呭彧宸?0.07锛屼富鎺?**100 epoch**锛?   200 epoch 鍦?FD003 鍑虹幇銆岀湡瀹?88鈥?30銆侀娴?284鈥?24銆嶇殑涓ラ噸楂樹及锛孨ASA 鍙嶈€屽彉宸€?   鍚屼竴鍗忚涓嬬殑 40 / 60 epoch 鍒嗗埆涓?51.319 / 51.768锛屽潎鍔ｄ簬 100 epoch锛堣棰勭畻琛級锛?   鎵€浠?100 epoch 鏄綋鍓嶉绠椾笅鐨勬渶浼樺彲琛岀偣锛岃€屼笉鏄€滆秺澶氳秺濂解€濄€?2. RMSE 涓?NASA 鍒嗘暟鏂瑰悜涓嶅畬鍏ㄤ竴鑷达細NASA 鏈€浣庢槸 **batch=64銆乴r=0.001銆?0 epoch** 鈫?   **142,927锛?43.4%锛?*锛孯MSE 51.282 涔熸帴杩戞渶浼橈紝鏄€孯MSE 涓?NASA 鍏奸【銆嶇殑澶囬€夈€?3. NASA 鍒嗘暟鐢辩湡瀹?RUL 200+ 鐨?FD004 闀垮鍛藉彂鍔ㄦ満涓诲锛堝熀绾垮崰 **96.3%**锛宔200 闄嶅埌 76.0%锛夛紝
   妯″瀷棰勬祴浠嶈鍘嬬缉鍦ㄧ害 40鈥?90 鐨勫尯闂达紱鍗曠嫭杩?NASA 瀹规槗杩囨嫙鍚堣繖鍑犲彴鍙戝姩鏈恒€?4. 瀵归珮浼板姞鏉冪殑鎹熷け鍦?15 epoch 鍐呭弽鑰屾伓鍖?NASA 鈥斺€?鍗曠函鍘嬩綆棰勬祴浼氭妸澶ч噺鏍锋湰鎺ㄥ叆
   銆屼綆浼般€嶅垎鏀紝`exp(-d/13)` 闅?|d| 澧為暱锛屾€诲垎鍙嶈€岀垎鐐搞€?5. 瀵?RUL鈮?00 鏍锋湰鍔犳潈锛堟潈閲?2锛変笉鍐嶅甫鏉?NASA 鏀剁泭锛?75,457锛屾瘮鏅€氶暱璁洿宸級锛?   RMSE 閫€鍖栧埌 52.184 鈫?璇ユ柟鍚戜笉鎴愮珛锛屼笉閲囩敤銆?
## 绉嶅瓙鏂瑰樊锛?026-11-16锛? 鏍?/ 4 绾跨▼锛?
瀵瑰墠涓ゅ悕閰嶇疆鍚勮窇 3 涓?seed锛?2/43/44锛岃缁?`public/train`銆佽瘎鍒?`public/validation`锛夛紝
瀹屾暣琛ㄨ `analysis/seed-variance.md`锛坄results.md` 鍚屾锛夛細

| 閰嶇疆 | RMSE 鍧囧€?卤 鏍囧噯宸?| NASA 鍧囧€?卤 鏍囧噯宸?| 鍗曟 RMSE |
| --- | --- | --- | --- |
| lr0.001_e100 | **51.391 卤 0.598** | 186,023 卤 36,998 | 51.074 / 51.018 / 52.080 |
| lr0.001_e60_b64 | 51.498 卤 0.705 | 246,492 卤 153,808 | 51.282 / 52.286 / 50.926 |

- 鐩稿鍩虹嚎 52.869 鐨勫钩鍧囨敼鍠?**-1.478 寰幆**锛岀瀛愭爣鍑嗗樊 0.598 鈮?鎻愬崌骞呭害鐨?40%锛?  鏈€宸?seed锛?2.080锛変粛浼樹簬鍩虹嚎锛屾柟鍚戠ǔ瀹氾紝浣嗕笉鑳藉绉扳€滄瘡娆￠兘鑳借窇鍒?51.07鈥濄€?- 涓や釜閰嶇疆 RMSE 鍧囧€煎彧宸?0.11锛? 绉嶅瓙鏍囧噯宸級锛孯MSE 涓婁笉鍙尯鍒嗭紱`e60_b64` 鐨?NASA 鏂瑰樊杈?15 涓囷紝
  鍙綔瀵圭収銆佷笉浣滀负涓婄嚎渚濇嵁銆?- 纭畾鎬э細`lr0.001_e100` seed 42 杩炶窇涓ゆ锛屽弬鏁?SHA-256 瀹屽叏涓€鑷达紙璁℃椂 27.8s / 40.7s 鍙槸鏈哄櫒璐熻浇宸紓锛夈€?
## 閰嶇疆鍙栬垗锛圧MSE 涓?NASA锛?
- **涓绘帹 100 epoch**锛歊MSE 51.074锛?3.4%锛夈€丯ASA 165k锛涘钩鍙颁富鎸囨爣鏄?RMSE锛屾渶宸垎缁勪篃鍦ㄩ棬绂佸唴銆?- 60 epoch + batch 64锛歴eed 42 鐨?NASA 142,927 鏈€濂斤紝浣嗙瀛愰棿 14.3 涓団€?2.3 涓囧墽鐑堟尝鍔紝**鍙綔瀵圭収**銆?- 200 epoch锛歊MSE 51.004 鐣ヤ紭锛屼絾 FD003 鍑虹幇銆岀湡瀹?88鈥?30 鈫?棰勬祴 284鈥?24銆嶇殑楂樹及锛孨ASA 鍙樺樊銆侀闄╅珮锛?  涓嶄笂绾裤€?
## Harness 闂幆楠岃瘉锛?026-11-16锛?
```bash
python3 -m harness.cli init --config configs/harness-c.member.json --force
python3 -m harness.cli run  --config configs/harness-c.member.json \
  --batch <鍚?train.jsonl / validation.jsonl 鐨勭湡瀹炵洰褰? --force-action retrain_lower_lr
```

杈撳嚭锛歚action: retrain_lower_lr(epochs=100, learning_rate=0.001)`銆乣decision: accept`銆?candidate RMSE **51.0736** / MAE 36.6851銆乬ate accepted锛堟渶宸垎缁?`target:high` 浠嶅湪闄愬唴锛夈€佽缁?32.8 s銆?`retrain`锛坧rofile 鐨?0.002锛変笌 `retrain_lower_lr`锛?.001锛夌殑鍒嗗弶鍦?`harness/actions.py`锛岄棴鐜』璧板悗鑰呫€?
SDK 鍙ｅ緞锛?1/17 鏇存柊锛屼互姝や负鍑嗭級锛氶槦闀垮凡鍦?`harness/sdk_runner.py:106-108` 鎶?C 鐨?retrain
鍩哄噯瀛︿範鐜囪涓?**0.001**锛宍retrain_lower_lr` 鍐嶄箻 `lower_lr_factor=0.5` 鈫?**0.0005**銆?鏃ф湰鍦?CLI 鐨?profile 瀛︿範鐜?0.002锛坄baselines/configs/C.json`锛夊彧褰卞搷 `harness/actions.py`
鐩存帴璇?profile 鐨勬棫璺緞锛屼笉鍐嶄唬琛?SDK 琛屼负銆俁EADME 姝ゅ墠鈥渞etrain 浠嶆槸 0.002銆佸缓璁粰 retrain
澧炲姞瀛︿範鐜囪鐩栤€濈殑鎻愮ず宸茶繃鏈燂紱璇ラ棶棰樺湪 SDK 涓凡淇锛?*涓嶉渶瑕佸啀鏀?`harness/`銆乣configs/`**銆?瀛︿範鐜囧繀椤荤湅姣忔鍐崇瓥閲屽疄闄呮墽琛岀殑 `learning_rate`锛屼笉鑳芥寜鍔ㄤ綔鍚嶇寽銆?
## 绮惧害鈥旇€楁椂鈥旈珮浼伴闄╋紙2026-11-17锛宨ssue #3锛?
鍚屼竴鐖舵鏌ョ偣銆佸悓涓€ seed銆乴r=0.001銆乥atch=256锛屼粎鏀?epoch锛涘畬鏁磋〃锛? 绾跨▼/4 绾跨▼鏍囩銆佹寜 RUL 鍖洪棿涓?FD 瀛愰泦锛夎 `analysis/budget-table.md`锛屽師濮嬭鏃朵笌鍙傛暟 SHA-256 瑙?`analysis/budget-{4t,1t}.json`銆?
| 绾跨▼/闄愰 | epoch | 璁粌涓綅/鏈€澶?(s) | 楠岃瘉 predict (s) | RMSE | MAE | 楂樹及鐜?| 姝ｈ宸?P95/P99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4t / taskset 0-3 | 40 | 6.5 / 6.5 | 0.02 | 51.3193 | 37.3223 | 56.8% | 80.5 / 106.3 |
| 4t / taskset 0-3 | 60 | 9.6 / 10.0 | 0.02 | 51.7675 | 37.6226 | 57.8% | 82.8 / 108.6 |
| **4t / taskset 0-3** | **100** | **16.2 / 16.4** | 0.02 | **51.0736** | **36.6851** | 56.0% | 80.7 / 106.1 |
| 4t / taskset 0-3 | 200 | 33.2 / 33.2 | 0.03 | 51.0044 | 36.7804 | 59.1% | 81.4 / 108.3 |
| 1t锛堟寮忛暅鍍忓彛寰勶級/ taskset 0 | 100 | 15.6 / 18.7 | 0.03 | 51.0736 | 36.6851 | 56.0% | 80.7 / 106.1 |

- 鍗?BLAS 绾跨▼涓?4 绾跨▼宸紓鍦ㄥ櫔澹板唴锛?6.2 vs 16.2 s 涓綅锛?t 涓夋 15.6/18.7 鏋佸€硷級锛?  璇存槑 MLP 灏忔壒閲忎笅绾跨▼鏁颁笉鏄摱棰堬紱姝ｅ紡闀滃儚鎸夊崟绾跨▼璁℃椂鍗冲彲锛屼笉瀛樺湪鈥滅嚎绋嬪鑷磋秴鏃垛€濄€?- 涓変釜棰勭畻閲?100 epoch 鏈€浼橈細40 / 60 鏇寸渷鏃朵絾 RMSE 鏇村樊锛?*60 epoch 鐢氳嚦鍔ｄ簬 40**锛岀煭绾夸笉鍗曡皟锛?  鎵€浠ヤ笉鑳芥妸鈥滄洿灏?epoch鈥濋粯璁ゅ綋鎴愰檷绾ф柟妗堛€?- 200 epoch 鐢ㄥ弻鍊嶆椂闂村彧鎹㈡潵 0.07 RMSE锛屼笖楂樹及鐜囧崌鍒?59.1%銆丗D003 楂樹及鐜?69.1%锛屼笉閲囩敤銆?- 璁℃椂鍣０锛氬悓涓€ 100 epoch 閰嶇疆鍦ㄤ笉鍚屾壒娆′负 **15.6鈥?7.8 s**锛涗笉鍚屾壒娆°€佷笉鍚岀嚎绋嬬殑绉掓暟涓嶅彲鐩存帴姣旇緝銆?  60 epoch + batch=64 浠嶅彧浣?NASA 鎸囨爣瀵圭収锛屼笉鏄€滄洿蹇殑闄嶇骇閰嶇疆鈥濓紙瀹冩湰韬洿鎱細36鈥?2 s锛夈€?- 娌℃湁鎵惧埌鍚屾椂婊¤冻鈥滄樉钁楁洿蹇?+ 鎸囨爣鍙帴鍙椻€濈殑鏇夸唬閰嶇疆锛涜嫢骞冲彴棰勭畻鏀剁揣锛屼紭鍏堝缓璁缉鐭獙璇?涓婃姤寮€閿€锛?  鑰岄潪闄嶄綆 epoch銆傚鐜帮細`budget_table.py --tag 4t/1t` + `--report`锛? 娆￠噸澶嶇殑涓綅鏁?鏈€澶у€硷級銆?
## 楂樹及灏鹃儴锛坕ssue #3锛?
涓绘帹 100 epoch 鐨勮宸彛寰勶細`error = pred - true`锛屾鍊?= 楂樹及锛涘垎浣嶆暟鍙栬嚜**姝ｈ宸瓙闆?*锛屼笉鏄叏鏍锋湰銆?
- 鏁翠綋锛氶珮浼扮巼 56.0%锛屾璇樊 P95 **80.7**銆丳99 **106.1**銆佹渶澶?**189.2** 寰幆銆?- 鎸夌湡瀹?RUL锛?0鈥?00 鍖洪棿楂樹及鐜?**85.5%**锛圥95 88.2锛夛紱0鈥?0 楂樹及鐜?64.1%锛?00鈥?50 67.9%锛?  150鈥?00 30.2%锛?00+ 鍙湁 7.3% 楂樹及浣?RMSE 97.65锛堟櫘閬嶄綆浼帮級锛屽嵆棰勬祴鏁翠綋琚帇缂╁湪绾?40鈥?90銆?- 鎸?FD锛欶D003 鏈€楂樹及锛?1.0%锛屾渶澶?189.2锛夛紝FD004 RMSE 鏈€楂?62.37銆?- 宸茬煡涓ラ噸楂樹及鏍锋湰浠嶉泦涓湪 FD004 闀垮鍛藉彂鍔ㄦ満锛堢湡瀹?397鈥?34 鈫?棰勬祴 120鈥?90锛夛紱
  杩欐槸璁粌闆?RUL 涓婇檺鍘嬬缉瀵艰嚧鐨勭郴缁熸€т綆浼板熬锛屼笉鏄殢鏈哄櫔澹般€?- 璇ョ粺璁″彧浣滈闄╄瘉鎹紝涓嶆敼鎴愮‖闂ㄧ锛涢槇鍊间笌鍙栬垗鐢遍槦闀挎寜骞冲彴棰勭畻鍐冲畾銆?
## 涓夎疆缁涓庡€欓€夋嫆缁濋摼锛坕ssue #3锛?
`experiments/retrain_chain.py` 鐢?*鐪熷疄** `harness.gates.compare`锛坮mse/lower/min_delta 0.01/
max_group_delta 0.05/max_train_seconds 900锛夊拰 `harness/_worker.py` 鐨?target 涓夊垎浣嶅垎缁勶紝
浠庡瘑灏佺埗妫€鏌ョ偣杩炵画璺戜笁杞紱鍊欓€夋鏌ョ偣榛樿璺戝畬鍗冲垹锛堜笉鍏ュ簱锛夈€?
| 杞?| 鐖?| 鐖?SHA-256 | 鍔ㄤ綔 | 瀹為檯 lr | epochs | 绱 | RMSE | 鐩稿鐖?| 闂ㄧ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1 | 瀵嗗皝 checkpoint | `abe506d33053` | retrain | 0.001 | 100 | 115 | 51.0736 | +3.40% | accept |
| r2 | r1 | `647f815e2fd7` | retrain_lower_lr | 0.0005 | 100 | 215 | 50.7599 | +0.61% | reject |
| r3 | r1锛堝疄闄呴€変腑鐖舵ā鍨嬶級 | `647f815e2fd7` | retrain | 0.001 | 100 | 215 | 51.0044 | +0.14% | reject |

- 绗簩杞粷瀵?RMSE 鍙嶈€屾洿濂斤紙50.7599锛夛紝浣?+0.61% < `min_delta=1%`锛屾寜鐜拌闂ㄧ蹇呴』鎷掔粷锛?  杩欒鏄庨棬绂佸亸淇濆畧锛岃兘闃测€滀负寰皬鍏紑澧炵泭鎹㈤闄┾€濄€傛槸鍚︽斁瀹芥槸闃熼暱鍐冲畾锛屾垚鍛樹笉鍔ㄩ棬绂併€?- 绗笁杞瘉鏄庢嫆缁濆悗浠嶄粠**瀹為檯閫変腑鐨勭埗妯″瀷**锛坮1锛夌画璁紝鑰屼笉鏄粠琚嫆鍊欓€夌户缁紱鐖?SHA 涓?r1 鍊欓€変竴鑷淬€?- 鍚屼唤鍏紑鎶曞奖杩炵画涓夎疆鍙瘉鏄庣姸鎬佷笌缁璺緞锛屼笉绛変簬澶氫釜鏈煡绉佹湁鎵规銆?
## 棰勭畻涓嶈冻涓庝腑鏂す鍏凤紙issue #3锛?
`experiments/failure_fixture.py` 鍦ㄧ湡瀹炶缁冭窇鍒颁竴鍗婃椂 SIGKILL锛屽苟妫€鏌ュ洓鏉′笉鍙牬鍧忕殑绾︽潫锛?
- 瀛愯繘绋嬮潪闆堕€€鍑猴紙SIGKILL 鈫?-9锛夛紱
- 杈撳嚭鐩綍涓嶄細鍐欏嚭 `checkpoint.npz`锛堝崐鎴愬搧涓嶄細琚綋鎴愭垚鍔熷€欓€夛級锛?- 鐖舵鏌ョ偣 SHA-256 鍓嶅悗涓€鑷达紙澶辫触杞笉淇敼鐖舵ā鍨嬶級锛?- `Model.load` 瀵逛笉瀹屾暣鐩綍鐩存帴鎶涢敊锛堥娴嬬璇讳笉鍒板崐鎴愬搧锛夈€?
鏈湴瀹炴祴锛歚killed_while_running=true`銆乣returncode=-9`銆乣artifacts=[]`銆佺埗 SHA 涓嶅彉銆?`incomplete_load_error="ValueError: checkpoint must be a regular file no larger than 16 MiB"`銆?澶辫触鍚庣殑鐘舵€佷繚鐣欍€佽疆娆＄粨鏉熶笌鐖朵骇鐗╂部鐢ㄥ睘浜庡叕鍏?SDK 鑱岃矗锛涙湰澶瑰叿涓庡瓙杩涚▼琛屼负璇存槑渚涢槦闀挎帴鍏ャ€?
## 绾跨▼涓庣‘瀹氭€?
- 绉嶅瓙 42/43/44 鍙敤浜?*绂荤嚎鏁忔劅鎬?*锛堝彧鏀?RNG 鎵规椤哄簭锛屼笉鏀圭壒寰?褰掍竴鍖栵級锛?  姝ｅ紡缁鍥哄畾鐖舵ā鍨嬪師濮?seed 42銆佺疮璁?epoch 涓?Adam 鐘舵€侊紝**涓嶅緱**閫氳繃鏀瑰啓鐖舵鏌ョ偣 seed
  杩芥眰鏇村ソ缁撴灉锛?鏅€氱画璁?涓?绂荤嚎鎵板姩瀹為獙"涓ょ鍙ｅ緞鍒嗗紑鎶ュ憡銆?- 鍚屼竴閰嶇疆杩炶窇涓ゆ鍙傛暟 SHA-256 涓€鑷达紙`budget_table.py` 姣忔閲嶅杩愯閮芥牎楠岋紱`seed_variance.py
  --repeat` 浜﹀悓锛夈€?- 浠ヤ笂楠岃瘉鍧囪蛋瀹樻柟 `baselines` 璁粌鍏ュ彛锛屾湭鏀?`harness/`銆乣configs/`銆乣docs/`銆?
## NASA 鍒嗘暟瀹炵幇

`experiments/nasa.py`锛?
```text
d = pred - true
d <  0锛堜綆浼帮級: exp(-d / 13) - 1
d >= 0锛堥珮浼帮級: exp( d / 10) - 1
score = mean(涓婂紡)
```

> 瀹樻柟 C-MAPSS 璁烘枃鐨勫垎鏁版槸娴嬭瘯闆嗘墍鏈夋牱鏈殑**姹傚拰**锛涜繖閲岀敤**姣忚鍧囧€?*锛屼究浜庤法瀛愰泦銆佽法
> 楠岃瘉闆嗘瘮杈冿紝鎺掑簭涓庢眰鍜屽彛寰勪竴鑷淬€傚钩鍙拌嫢鎸夋€诲拰缁欏垎锛屼箻浠ヨ鏁板嵆鍙崲绠楋紙23,049 琛岋級銆?
鍚屾椂杈撳嚭鎸?FD 瀛愰泦銆佹寜鐪熷疄 RUL 鍖洪棿锛?/50/100/150/200+锛夌殑 RMSE / MAE / NASA / 楂樹及鐜囷紝
鐢ㄤ簬 `analysis/diagnostics.md` 涓?`error-analysis.md`銆?
## 澶嶇幇瀹為獙

```bash
python3 tasks/c-engine/experiments/run_experiments.py \
  --package 绔炶禌璁粌鍖?cpu-c-guide-20261110-v1 \
  --out tasks/c-engine/analysis
```

6 鏍?CPU锛圴M锛?.0.2 鍐呭崟绾跨▼ NumPy锛夊疄娴嬬害 **5.5 鍒嗛挓锛?31 绉掞級**锛岃鐩?18 缁勫疄楠岋紙13 缁勮秴鍙?+ 2 缁勯潪瀵圭О鎹熷け + 3 缁勫姞鏉冿級锛岃緭鍑?`results.json`銆?`results.md`銆乣diagnostics.md`銆傝缁冨彧鐢?`public/train.jsonl`锛岃瘎鍒嗗彧鐢?`public/validation.jsonl`锛堜笉娉勬紡锛夈€傚彧璺戝叾涓嚑缁勫仛蹇€熷鐜版椂鐢?`--only`锛?
```bash
python3 tasks/c-engine/experiments/run_experiments.py \
  --package 绔炶禌璁粌鍖?cpu-c-guide-20261110-v1 --out /tmp/quickcheck \
  --only lr0.001_e100,w_highrul1_e100
```

## 浠ｇ爜璐ㄩ噺涓庨獙璇?
- 璁粌寰幆鍙湁涓€浠斤細`experiments/run_experiments.py::fit` 涓庡畼鏂?`Model.fit` 閫愪綅涓€鑷达紙鍚屼竴 RNG 娴併€?  batch 椤哄簭銆佹搴﹁鍓?5.0銆丄dam 鏇存柊锛夛紱`sample_weight` / `over_weight` 鍙敼鎹熷け鏉冮噸锛屼笉鏀规暟鍊艰矾寰勩€?- 鏁版嵁鍙ｅ緞锛?8 缁勫疄楠屽叏閮ㄥ彧鍦?`public/train.jsonl`锛?13,089 琛岋級涓婄画璁紝鍙湪
  `public/validation.jsonl`锛?3,049 琛岋級涓婅瘎鍒嗭紱`lr0.001_e100` 涓庡畼鏂规爣鍑嗗叆鍙?  锛坄baselines.train --epochs 100 --learning-rate 0.001`锛変袱娆＄嫭绔嬭繍琛岀粨鏋滀竴鑷达細
  **RMSE 51.07364086724177 / MAE 36.68510290083291**銆?- `experiments/nasa.py`锛氳緭鍏ュ舰鐘?/ 鏈夐檺鎬?/ 闈炵┖鏍￠獙銆佹孩鍑轰繚鎶ゃ€佹寜 meta 鍒嗙粍鍚戦噺鍖栥€佽瘖鏂〃鐢熸垚銆?- `adapter.py`锛氬叆鍙ｆ枃浠舵鏌ャ€佽矾寰勪笌鍙傛暟鏍￠獙銆佸師瀛愬啓 `checkpoint.parent.json`銆佸瓙杩涚▼杩斿洖鍊兼鏌ャ€?- 24 涓崟鍏冩祴璇曪紙16 涓?NASA + 8 涓潯浠跺寲/鐖堕敋瀹氾級+ 瀹樻柟 9 涓熀绾挎祴璇?+ `ruff check --select E,F,W,B --line-length 120` 闆堕棶棰橈細

```bash
python3 -m unittest discover -s tasks/c-engine/tests
(cd tasks/c-engine && python3 -m unittest discover -s baselines/tests)
python3 -m ruff check tasks/c-engine/adapter.py tasks/c-engine/experiments tasks/c-engine/tests \
  --select E,F,W,B --line-length 120
```

## 璁板綍鍒?SwanLab

宸插畬鎴?6 鏉″叕寮€璁板綍锛堢粍缁?`crmd_bjut`锛岄」鐩?`industrial-self-evolution`锛夛細

| 闃舵 | 瀹為獙鍚?| RMSE锛堝墠鈫掑悗锛?| 閾炬帴 |
| --- | --- | --- | --- |
| p10 鍩虹嚎澶嶇幇 | `20261115_member4_p10_engine-baseline_v1_none_s42` | 82.37 鈫?52.87 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vukynv0n |
| p30 闄嶅涔犵巼闀胯 | `20261115_member4_p30_engine-mlp_v1_lr0.001-e100_s42` | 52.87 鈫?51.07 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/uzrlhxse |
| p30 瀛︿範鐜囧鐓?| `20261115_member4_p30_engine-mlp_v1_lr0.002-e100_s42` | 52.87 鈫?51.23 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/jeq1wp1t |
| p10 瀹樻柟鐖跺娴?| `20261117_member4_p10_C_official-parent_public-v1_none_s42` | 瀹樻柟鐖?51.07 澶嶆祴 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j1bj2iyk |
| p30 宸ュ喌鏉′欢鍖栵紙prefix3锛屾棫锛?| `20261117_member4_p30_C_condition-kmeans6_public-v1_cond150_s42` | 51.07 鈫?48.49 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ae47dlp9 |
| p30 娑堣瀺锛堝悓鐖跺悓杞暟銆佹棤鏉′欢鍖栵級 | `20261117_member4_p30_C_plain_public-v1_plain150_s42` | 51.07 鈫?51.69 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/h7fceb2t |
| p30 settings 涓诲€欓€夛紙鏂帮級 | `20261118_member4_p30_C_condition-settings-k6_public-v1_cond150_s42` | 51.07 鈫?**46.56** | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/1shtng1a |

澶嶇幇鍛戒护锛?
```bash
export SWANLAB_API_KEY=...   # 鍥㈤槦缁勭粐 crmd_bjut 涓嬬殑璐﹀彿
python3 scripts/train_logged.py \
  --package-root tasks/c-engine --profile C \
  --train 绔炶禌璁粌鍖?cpu-c-guide-20261110-v1/public/train.jsonl \
  --validation 绔炶禌璁粌鍖?cpu-c-guide-20261110-v1/public/validation.jsonl \
  --from-baseline 绔炶禌璁粌鍖?cpu-c-guide-20261110-v1/checkpoint.npz \
  --epochs 100 --learning-rate 0.001 \
  --output tasks/c-engine/runs/p30-lr001-e100 \
  --experiment-name 20261115_member4_p30_engine-mlp_v1_lr0.001-e100_s42 \
  --member member4 --stage p30 --hypothesis "lr=0.001 闀胯闄嶄綆 RMSE 涓?NASA 鍒嗘暟" \
  --mode online
```

## 鏂囦欢

- `experiments/nasa.py`锛歂ASA 鍒嗘暟涓庡垎鍖洪棿鎶ュ憡
- `experiments/run_experiments.py`锛?8 缁勫彉浣撳疄楠岋紙13 缁勮秴鍙?+ 2 缁勯潪瀵圭О鎹熷け + 3 缁勫姞鏉冿級锛宍--only` 鏀寔瀛愰泦澶嶈窇
- `experiments/seed_variance.py`锛氬墠涓ゅ悕閰嶇疆鐨勫 seed 鏁忔劅鎬?+ 閲嶅杩愯纭畾鎬?- `experiments/budget_table.py`锛氱簿搴︹€旇€楁椂鈥旈珮浼板熬閮ㄥ鐓э紙1t/4t 鏍囩 + `--report` 鍚堝苟锛?- `experiments/retrain_chain.py`锛氫笁杞?accept/reject 闂幆銆佺湡瀹為棬绂佷笌鐖?SHA 閾?- `experiments/failure_fixture.py`锛氳缁冧腑鏂?澶辫触澶瑰叿涓庡瓙杩涚▼琛屼负璇存槑
- `tests/test_nasa.py`锛歂ASA 鍒嗘暟銆佸垎缁勬姤鍛婁笌璇婃柇杈撳嚭鐨?16 涓崟鍏冩祴璇?- `tests/test_condition.py`锛氬伐鍐垫潯浠跺寲涓庣埗閿氬畾鐨?8 涓崟鍏冩祴璇?- `analysis/error-analysis.md`锛氫竴椤佃宸垎鏋愶紙瀛愰泦 / RUL 鍖洪棿 / 鐏鹃毦鏍锋湰锛?- `analysis/results.{json,md}`銆乣analysis/diagnostics.md`锛氬疄楠屽師濮嬬粨鏋?- `analysis/seed-variance.{json,md}`銆乣analysis/budget-table.md`銆乣analysis/retrain-chain.{json,md}`锛歴eed銆侀绠椼€佺画璁摼璇佹嵁
- `analysis/issue5-experiments.md`锛氬伐鍐垫潯浠跺寲锛圥1 鏈哄埗锛夌殑瀹屾暣瀹為獙璁板綍

## issue #4锛氱洰鏍囧彉鎹笌 holdout 鏍囧畾锛堟湭杈?1% 绾匡級

渚濇嵁 GitHub issue #4锛?026-11-17 鏀硅繘瑕佹眰锛涙鏂囧彧鍦?issue锛屼笉鍦ㄤ粨搴擄級灏濊瘯浜嗐€岀洰鏍囧彉鎹?+ 璁粌渚?holdout 鏍囧畾銆嶆柟鍚戯紝缁撹濡備笅銆傚叏閮ㄥ疄楠?*鍙敤 public/train 鎷熷悎**锛宲ublic/validation 浠呯敤浜庤瘎鍒嗭紱鐖舵鏌ョ偣銆乻eed銆佺疮鍔犳鏁般€丄dam 鐘舵€佸潎鏈敼鍐欍€?
### 鏂规硶

- 鐩爣鍙樻崲锛堟柊澧?`--target-transform`锛岄粯璁?`none`锛夛細璁粌鐩爣鏀逛负 `sqrt(RUL)` 鎴?`log1p(RUL)`锛屾爣鍑嗗寲涓庢崯澶遍兘鍦ㄥ彉鎹㈢┖闂磋繘琛岋紝棰勬祴鏃跺弽鍙樻崲骞舵埅鏂负闈炶礋銆俙sqrt` 閫傚悎鍘嬩綇浣?RUL 娈电殑姝ｅ亸宸紝`log1p` 鍘嬪緱鏇寸嫚浣嗕細鎶婇珮 RUL 娈垫媺浣庛€?- 璁粌渚ф爣瀹氾紙鏂板 `--target-calibration linear_holdout`锛岄粯璁ゅ叧闂級锛氳缁冪粨鏉熷悗鍦?*鐣欏嚭璁粌鍙戝姩鏈?*锛堟牱鏈?ID 涓?`unit % 4 == 0`锛屽叡 27,821 琛岋級涓婃嫙鍚堝崟璋冪嚎鎬ф槧灏?`y 鈮?a路p + b`锛屽啓杩?checkpoint 鐨?`meta.target_calibration`锛岄娴嬮樁娈佃嚜鍔ㄥ簲鐢ㄣ€備笉浣跨敤 validation 鎷熷悎锛屼篃涓嶆敼鍔ㄩ娴嬬殑杈撳叆/杈撳嚭 schema銆?- 涓や釜鍙傛暟閮戒笉浼犳椂锛岃缁冧笌棰勬祴琛屼负涓庡畼鏂瑰熀绾块€愪綅涓€鑷达紙鍥炲綊瑙佷笅锛夈€?
### 缁撴灉锛坧ublic/validation锛?3,049 琛岋級

| 閰嶇疆 | 璁粌 | 鍘熷 RMSE | 鏍囧畾鍚?RMSE | MAE | low | mid | high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 鐖舵ā鍨?| 鈥?| 52.8686 | 鈥?| 38.8998 | 37.41 | 41.33 | 72.93 |
| sqrt, 300ep, lr 0.0007, b256 | ~130s | 51.3138 | 50.8530 | 36.8713 | 33.40 | 41.87 | 70.21 |
| sqrt, 200ep, lr 0.0007, b128 | ~52s | 51.0122 | 50.8083 | 36.8582 | 33.35 | 42.00 | 70.05 |
| sqrt, 200ep, lr 0.0007, b64 | ~67s | 51.1353 | **50.7476** | 36.7055 | 32.96 | 42.46 | 69.82 |
| sqrt, 400ep, lr 0.0005, b64 | ~130s | 鈥?| 52.7284 | 38.1197 | 33.55 | 45.56 | 71.98 |
| log1p, 100ep, lr 0.001, b256 | ~21s | 52.8361 | 鈥?| 36.1240 | 26.11 | 38.69 | 79.08 |

> 鍒嗙粍瀹氫箟锛氭寜 validation 鐪熷疄 RUL 涓夊垎浣嶅垏 `low/mid/high`锛屼笌 Harness 闂ㄧ鍚屽彛寰勩€傞獙鏀朵笂闄愶細high 鈮?72.93脳1.05 = 76.58銆乵id 鈮?43.40銆乴ow 鈮?39.28銆?
### 缁撹

1. **鏈€浼樺彲琛屽€欓€?= sqrt + 200ep/lr 0.0007/b64 + holdout 绾挎€ф爣瀹氾紝RMSE 50.7476**锛堢浉瀵?51.0736 鏀瑰杽 0.64%锛夛紝涓夌粍鍧囨弧瓒?鈮?% 閫€鍖栵紙low 32.96銆乵id 42.46銆乭igh 69.82锛夛紝楂樹及鐜囩敱 0.572 闄嶅埌 0.638锛堟爣瀹氬悗鐣ュ崌锛岃鏄庡熬閮ㄨ鎷夊洖浣嗕綆 RUL 娈典笉鍐嶈绯荤粺鎬у帇浣庯級銆?2. **鏈揪鍒?issue #4 鐨?1% 閫氳繃绾?50.5629**锛屽樊璺?0.185銆傜洰鏍囧彉鎹㈠崟鐙娇鐢ㄥ彧鑳藉埌 51.31鈥?1.51锛沴og1p 浼氱壓鐗查珮 RUL 娈碉紙high 79.08锛岃秴鍑虹粍闄愶級锛涘崟绾爣瀹氫細鎶?mid 鎶珮锛?00ep/lr 0.0005 璁粌涓嶇ǔ锛?2.73锛夈€?3. 鏍囧畾鏀剁泭瀛樺湪鈥滆嚜璇勨€濇垚鍒嗭細鐢ㄥ伓鏁?濂囨暟鍙戝姩鏈哄垎鍗婅缁冨仛 out-of-fold 鏍￠獙鏃讹紝璺ㄦā鍨嬪彲杩佺Щ鐨勬枩鐜囧彧鏈?1.014锛堝叏閲忔ā鍨嬬暀鍑烘涓婃嫙鍚堝埌 1.023锛夛紝璇存槑绾挎€ф槧灏勭殑鍙縼绉婚儴鍒嗘湁闄愶紝涓嶈兘鎹瀹ｇО绋冲畾绐佺牬銆?4. 鏈噰鐢ㄧ殑璺紙渚涢槦闀垮喅绛栵級锛氭寜 settings 宸ュ喌鍒嗙兢杈撳嚭鍋忕疆/涓撳娣峰悎锛坕ssue 鏂瑰悜鈶★級銆?.5/0.9 鍒嗕綅鍙屽ご锛堟柟鍚戔懀锛夈€傛柟鍚戔憽 鍦ㄧ埗妯″瀷涓婂仛杩?settings 绾挎€ф牎姝ｏ紝validation 52.3360锛屼粛涓嶈冻浠ヨ繃绾裤€?
### 澶嶇幇

```bash
cd tasks/c-engine
PKG="../../绔炶禌璁粌鍖?cpu-c-guide-20261110-v1"
python -m baselines.train --profile C --resume "$PKG/checkpoint.npz" \
  --train "$PKG/public/train.jsonl" --validation "$PKG/public/validation.jsonl" \
  --epochs 200 --learning-rate 0.0007 --batch-size 64 \
  --target-transform sqrt --target-calibration linear_holdout \
  --output runs/issue4-best
```

鍥炲綊锛圴M锛孭ython 3.12.3 / NumPy 1.26.4锛夛細`python -m unittest discover -s tasks/c-engine/tests -v`銆乣(cd tasks/c-engine && python -m unittest discover -s baselines/tests -v)`銆乣python scripts/check_adapter.py c-engine` 鍏ㄩ儴閫氳繃锛涚埗妫€鏌ョ偣浠嶈緭鍑?`rmse=52.8685725661115`銆乣predict={"outputs":{"value":178.08005288179857}}`锛屽嵆涓嶆敼鍙傛暟鏃朵笌瀹樻柟涓€鑷淬€?
## issue #5锛氬伐鍐垫潯浠跺寲锛圥1 鏈哄埗锛?026-11-18 鏇存柊锛歴ettings 鍒楋級

渚濇嵁 GitHub issue #5锛圓/B/C 鏈€缁堜换鍔′功锛夊湪瀹樻柟鐖舵ā鍨嬩笂楠岃瘉銆岃繍琛屽伐鍐垫潯浠跺寲銆嶆柟鍚戙€?*榛樿鍏抽棴**锛屼笉浼犲弬鏁版椂涓庡畼鏂瑰熀绾块€愪綅涓€鑷淬€?
### 鏈哄埗

- 鐢?C 鐪熸鐨?**settings 涓夊垪**锛堝垪搴?`sensors(21) + settings(3)`锛屽嵆鐗瑰緛鐭╅樀鏈€鍚?3 鍒楋級鍋?KMeans锛歬=6锛堜笌 C-MAPSS 鐨?6 涓伐鍐典竴鑷达級銆佸浐瀹?seed 42銆?0k 瀛愰噰鏍枫€?5 娆¤凯浠ｏ紱鑱氱被璺濈鍏堟寜璁粌闆?settings 鍧囧€?鏍囧噯宸爣鍑嗗寲锛岄伩鍏嶉噺绾蹭富瀵笺€?- 瀵规瘡涓皣鐨?21 涓紶鎰熷櫒閫氶亾鍗曠嫭璁＄畻鍧囧€?鏍囧噯宸紱璁粌涓庨娴嬫椂鎸夋牱鏈渶杩戠殑 settings 绨囧仛绨囧唴鏍囧噯鍖栵紙`clip(-10, 10)`锛夛紱settings 涓夊垪浠嶇敤鍏ㄥ眬缁熻閲忥紝缃戠粶缁撴瀯銆佹崯澶便€佷紭鍖栧櫒銆乻chema 涓庤緭鍑烘牸寮忎笉鍙樸€?- 妫€鏌ョ偣 `meta.condition_normalization` 璁板綍 `columns="settings"`銆佺皣涓績銆佺皣鍐呯粺璁′笌 settings 缁熻锛岄娴嬫椂鍙畬鍏ㄥ鐜帮紱涓嶅惈璇ュ瓧娈电殑鏃ф鏌ョ偣鑷姩鍥為€€涓哄叏灞€鏍囧噯鍖栥€傛棫鐨勩€屽墠 3 鍒楋紙鍓?3 涓紶鎰熷櫒閫氶亾锛夈€嶈仛绫讳繚鐣欎负娑堣瀺鍙樹綋锛屽彲鐢?`--condition-columns prefix3` 澶嶇幇銆?- 鍙€変繚瀹堝彉浣擄細`--parent-blend-alpha 伪` 鎶婃柊妯″瀷涓庣埗缃戠粶鎸?`伪路鏂?+ (1-伪)路鐖禶 娣峰悎锛涚埗鏉冮噸銆佺埗 mean/scale 涓庣埗 target 缂╂斁鍏ㄩ儴鍐欏叆 checkpoint 鐨?`meta.parent_blend`锛岃嚜鍖呭惈銆佷笉渚濊禆澶栭儴鏂囦欢銆?
### 缁撴灉锛坧ublic/validation锛?3,049 琛岋級

**瀹樻柟鐖舵ā鍨嬪娴嬶紙issue #5 鎸囧畾鐖?SHA-256 = `8b69917de28ba7768aa24f09c73fa4d61dbc10a4571fe1c9cab2ea6e95ea964e`锛?*

| 鍙樹綋 | RMSE | MAE | NASA | 楂樹及鐜?| 姝ｈ宸?P95 | P99 | 鏈€澶ф璇樊 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 瀹樻柟鐖舵ā鍨嬶紙100ep锛?| 51.0736 | 36.6851 | 165,117 | 0.5604 | 80.7 | 106.1 | 189.2 |
| 鍚岀埗缁 150ep锛堟棤鏉′欢鍖栵紝娑堣瀺锛?| 51.6860 | 36.7189 | 261,600 | 0.5360 | 81.0 | 109.6 | 199.3 |
| 鏉′欢鍖?prefix3-k6 150ep锛堟棫鍒楋紝娑堣瀺锛?| 48.4946 | 33.7794 | 1,038,872 | 0.5430 | 75.9 | 115.8 | 222.9 |
| **鏉′欢鍖?settings-k6 150ep锛堜富鍊欓€夛級** | **46.5584** | **32.3433** | 1,589,487 | 0.5488 | 73.2 | 116.0 | 238.2 |
| settings-k6 150ep + 鐖堕敋瀹?0.75锛堥儴缃插閫夛級 | 46.8683 | 32.6594 | 299,457 | 0.5663 | 76.0 | 112.3 | 221.2 |
| settings-k6 200ep | 46.4318 | 32.5589 | 鈥?| 鈥?| 鈥?| 鈥?| 鈥?|
| settings-k6 300ep | 46.4322 | 32.3918 | 鈥?| 鈥?| 鈥?| 鈥?| 鈥?|

- 閫氳繃绾?鈮?50.5629锛堢浉瀵瑰畼鏂圭埗 鈮?%锛夛細涓诲€欓€?46.5584锛屾敼鍠?**8.84%**銆?- target 鍒嗙粍锛堥棬绂佸悓鍙ｅ緞锛屽垏鐐?72/145锛夛細瀹樻柟鐖?33.71 / 40.04 / 71.61 鈫?涓诲€欓€?**26.41 / 37.77 / 66.09**锛堢浉瀵?鈭?1.7% / 鈭?.7% / 鈭?.7%锛屼笁缁勫叏閮ㄦ敼鍠勶紝闂ㄧ鍏佽 鈮?% 鐩稿鎭跺寲锛夈€?- FD 瀛愰泦锛氱埗 39.24 / 40.19 / 50.54 / 62.37 鈫?涓诲€欓€?36.87 / 38.22 / 45.49 / 55.87锛屽洓涓瓙闆嗗叏閮ㄦ敼鍠勩€?- 闀垮鍛藉尯闂达紙RUL鈮?00锛夛細鐖?RMSE 97.647銆佸钩鍧囧亸宸?鈭?9.0銆佷綆浼板崰姣?92.7% 鈫?涓诲€欓€?87.999銆佸钩鍧囧亸宸?鈭?6.9銆佷綆浼板崰姣?89.1%锛岀郴缁熸€т綆浼版敹绐勶紱浣嗚鍖洪棿鍙崰 NASA 鎬婚噺绾?3%锛堢埗 87.6%锛夛紝鏈増灏鹃儴椋庨櫓骞朵笉鍦ㄩ暱瀵垮懡娈点€?- **鐪熷疄鏁村彂鍔ㄦ満 holdout**锛堟妸 `unit % 4 == 0` 鐨?27,821 琛屼粠璁粌涓墧闄ゃ€佷粎鐢ㄥ墿浣?85,268 琛岄噸璁紝鍐嶅湪杩?27,821 琛屼笂璇勪及锛夛細鐖?RMSE 52.2704 / MAE 37.5754 / NASA 123,107 / 鏈€澶ф璇樊 169.6 鈫?涓诲€欓€?**48.7425** / **34.3736** / NASA 130,926 / 鏈€澶ф璇樊 213.8銆俁MSE 鍦ㄦ湭瑙佽繃鐨勫彂鍔ㄦ満涓婃敼鍠?**6.75%**锛岃鏄庢満鍒朵笉鏄楠岃瘉闆嗙殑杩囨嫙鍚堬紱浣?NASA 涓庢渶澶ц宸弽鑰岀暐宸紝璇存槑銆屽崟鍙扮洰鏍囧昂搴﹀鎺ㄣ€嶆槸鏈哄埗鎬ч闄╋紝涓嶅彧瀛樺湪浜庨獙璇侀泦銆?- 娑堣瀺锛氬悓涓€瀹樻柟鐖剁画璁?150ep銆佷笉鍋氭潯浠跺寲涓?51.6860锛涙棫鐨?prefix3 鏉′欢鍖栦负 48.4946锛涙崲鎴愮湡姝?settings 鍒楀悗涓?46.5584鈥斺€旇鏄庢敹鐩婃潵鑷€屾寜鐪熷疄宸ュ喌鍒嗗眰銆嶏紝鑰屼笉鏄璁?50 epoch 鎴栦竴鑸€х殑鑱氱被骞虫粦銆?- 纭畾鎬э細涓诲€欓€変袱娆＄嫭绔嬭繍琛?checkpoint SHA 涓€鑷达紙`sha256:33804f65794c0a79鈥锛夛紝璁粌 37.4鈥?4.2 s锛堝崟绾跨▼锛屽惈缂撳瓨棰勭儹宸紓锛夛紱鐖舵枃浠惰缁冨墠鍚?SHA 涓嶅彉锛坄8b69917d鈥锛夈€?- 灏鹃儴椋庨櫓锛?*96.9% 鐨?NASA 琛屽潎鍊硷紙1,589,487锛夋潵鑷崟鍙?FD003 unit 73**锛?15 琛岋紝鐪熷疄 RUL 0鈥?14銆侀娴?9.6鈥?72.3銆佹渶澶ц宸?+238.2锛涘叾鍚?FD004 unit 201 鍗?1.7%銆乽nit 179 鍗?1.3%锛夛紱鐖堕敋瀹?0.75 鍙妸 NASA 鍘嬪洖 299,457銆丷MSE 浠嶄负 46.8683锛屼絾 伪 鍦?validation 涓婇€夊畾銆佸瓨鍦ㄩ€夋嫨鍋忓樊锛屽彧浣滀负閮ㄧ讲澶囬€夛紙榛樿鍏抽棴锛夈€傝繖鏄瘹瀹炴姭闇茬殑鍙栬垗锛氫富鎸囨爣鏇村ソ锛屼絾 NASA 灏鹃儴鏇村樊銆?- 涓庢棭鏈熷紑鍙戞湡缁撴灉鐨勪竴鑷存€э細鐢?15ep 鏈湴鍩虹嚎鐖讹紙`98ec6e30鈥锛孯MSE 52.8686锛夋椂 prefix3 鏉′欢鍖?= 48.5057锛涙崲瀹樻柟鐖跺悗 prefix3 = 48.4946锛屾満鍒剁粨璁轰笉鍙樸€?- 鏁版嵁缂撳瓨锛堥浂鎹熷け鎻愰€燂級锛歚read_dataset` 鐜板湪鏀寔 JSONL鈫抧pz 缂撳瓨锛坄CONTEST_DATASET_CACHE` 鎸囧畾鐩綍锛岄粯璁や复鏃剁洰褰?+ 鍖呭唴 `.cache`锛夛紱113,089 琛岃缁冮泦鍐疯В鏋?8.83 s 鈫?鐑紦瀛?0.17 s锛岀鍒扮澧欓挓 55.0 s 鈫?46.65 s锛屾寚鏍囦笌 checkpoint SHA 閫愪綅涓嶅彉銆?
### 澶嶇幇

```bash
cd tasks/c-engine
PARENT="/path/to/parents/C-parent-8b69917d/checkpoint.npz"   # 浣跨敤鍓嶅厛鏍￠獙 SHA-256 = 8b69917d鈥?PKG="../../绔炶禌璁粌鍖?cpu-c-guide-20261110-v1"
export BASELINE_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m baselines.train --profile C --resume "$PARENT" \
  --train "$PKG/public/train.jsonl" --validation "$PKG/public/validation.jsonl" \
  --epochs 150 --learning-rate 0.001 --batch-size 256 \
  --condition-normalize kmeans6 --output runs/cond150-settings
# 鏈熸湜 rmse=46.558359鈥?mae=32.343344鈥?```

瀹屾暣琛ㄦ牸銆乲/epoch 鏁忔劅鎬с€佸弬鏁拌〃涓庨檺鍒惰 `analysis/issue5-experiments.md`銆?
### 绨囨暟 k 涓?epoch 鎵弿锛坰ettings 鍒楋紝缁撹锛氱淮鎸?150ep / k=6锛?
鍦ㄥ畼鏂圭埗涓婂浐瀹?seed=42銆乴r=0.001銆乥atch=256銆佸崟绾跨▼锛屽彧鏀?k 涓?epoch锛?
| 閰嶇疆 | RMSE | MAE | 璁粌绉掓暟 |
| --- | --- | --- | --- |
| k=4, 150ep | 49.3652 | 34.6714 | 42 |
| **k=6, 150ep锛堜富鍊欓€夛級** | **46.5584** | **32.3433** | 44 |
| k=8, 150ep | 46.8331 | 32.5667 | 46 |
| k=6, 200ep | 46.4318 | 32.5589 | 58 |
| k=6, 300ep | 46.4322 | 32.3918 | 88 |

缁撹锛歬=6 涓?C-MAPSS 鐨勭湡瀹炲伐鍐垫暟涓€鑷达紝鏄渶浼樼偣锛?00/300ep 鍙妸 RMSE 鍐嶉檷绾?0.13锛?.27%锛夛紝鍗存妸璁粌鏃堕棿缈诲€嶃€佸苟鎶婂熬閮ㄦ帹寰楁洿鏋佺锛屽睘浜庛€岀敤灏鹃儴椋庨櫓鎹?0.3% 鎬诲垎銆嶏紝**涓嶉噰绾?*锛涗富鍊欓€夌淮鎸?150ep / k=6銆俙--condition-clusters` 涓?`--condition-columns` 鍙傛暟淇濈暀锛屼究浜庡鐜版壂鎻忋€?
### 缁欓槦闀跨殑鍙傛暟琛?
| 鍙傛暟 | 榛樿 | 浣滅敤 | 鎺ㄨ崘鏉′欢 | 澶辫触鏉′欢 |
| --- | --- | --- | --- | --- |
| `--condition-normalize` | `none` | 鎸?settings 鑱氭垚 6 绨囧悗鍋氱皣鍐呬紶鎰熷櫒鏍囧噯鍖栵紝缁熻閲忓彧鐢?train | C 浠诲姟銆?4 缁村洖褰?schema銆乻ettings 鍒嗗竷绋冲畾 | 闈炲洖褰掋€侀潪 24 缁淬€佽緭鍏ラ潪鏈夐檺 |
| `--condition-columns` | `settings` | 鑱氱被鎵€鐢ㄥ垪锛歴ettings=灏鹃儴 3 鍒楋紙鎺ㄨ崘锛夛紱prefix3=鏃х殑澶撮儴 3 鍒楋紙浠呭鐜帮級 | 榛樿 settings锛涘鐜版棫瀹為獙鐢?prefix3 | 鈥?|
| `--condition-clusters` | `6` | 绨囨暟锛?..32 | 6锛堜笌 C-MAPSS 6 宸ュ喌涓€鑷达級 | 绨囧お灏忓鑷寸皣鍐呯粺璁′笉瓒筹紙<2 琛屼細鎶ラ敊锛?|
| `--parent-blend-alpha` | 鍏抽棴 | (0,1] 鏂版ā鍨?鐖剁綉缁滄贩鍚堬紝鐖舵潈閲嶈嚜鍖呭惈鍐欏叆 checkpoint | 闇€瑕佸帇鍗曞彴楂樹及灏鹃儴銆佺埗妯″瀷鏈彉 | 鏃?`--resume`銆乻chema 涓嶇銆佺埗妯″瀷甯?transform/calibration |


## 鏇村缃戠粶鐨勬帰绱紙鏈噰绾筹紝issue #5 鍚庣画锛?
settings 鍒楁潯浠跺寲涔嬪悗锛屾垜浠張璇曚簡鍔犲闅愯棌灞傦紝缁撹鏄?*鏀剁泭閫掑噺锛屼富鍊欓€変繚鎸?32 瀹?*锛?
| 鍙樹綋 | RMSE | MAE | 璇存槑 |
| --- | --- | --- | --- |
| cond150-settings锛堜富鍊欓€夛級 | 46.5584 | 32.3433 | 宸蹭袱娆＄‘瀹氭€ч獙璇併€丼wanLab 1shtng1a銆乮ssue #5 鍥炴姤 |
| 浠庨浂鍔犲 hidden=48 | 46.7884 | 32.8396 | 鏇村樊 |
| 浠庨浂鍔犲 hidden=64 | 46.7529 | 32.7876 | 鏇村樊 |
| 浠庨浂鍔犲 hidden=96 | 46.8544 | 32.7938 | 鏇村樊 |
| 32鈫?28 闆跺～鍏呰縼绉?+ 150ep@5e-4 | 46.3815 | 32.2927 | 鐩稿涓诲€欓€?鈭?.38% |
| 涓婅堪鍐嶅姞 150ep@3e-4 | 46.5136 | 32.2951 | 鍥為€€锛屼笉閲囩敤 |
| 蹇収/澶氭牱鎬ч泦鎴愶紙鍚?widen128锛?| 46.38鈥?6.41 | 鈥?| 鐩稿鍗曟ā鍨嬫棤绋冲畾鏀剁泭 |

闆跺～鍏呰縼绉荤敤 `experiments/widen_checkpoint.py`锛?-input/--output/--hidden 128锛夛細鎶?w1/w2/b1 涓?Adam 鐭╂寜鍒?琛岃ˉ闆讹紝杩佺Щ鍚庡墠鍚戜笌鍘熷瓙妯″瀷閫愪綅涓€鑷达紝鍐嶇敤 baselines.train --resume 缁х画璁粌銆?
**鍐崇瓥**锛氭湰杞笉鏇挎崲涓诲€欓€夈€傚師鍥狅細鈶?widen128 鍙窇杩囦竴娆★紝鏈仛鍚岄厤缃簩娆＄‘瀹氭€ч獙璇侊紱鈶?0.38% 鏀剁泭灏忎簬鎹㈠€欓€夐渶閲嶈窇娴嬭瘯銆佹枃妗ｄ笌鍏紑璁板綍鐨勯闄╋紱鈶?瀹樻柟鐖舵ā鍨嬩笂鐨勪富涓诲紶宸叉槸 8.84% 涓斿凡瀹℃牳/鍥炴姤銆倃iden128 浣滀负涓嬩竴杞€欓€夋柟鍚戣褰曞湪姝ゃ€