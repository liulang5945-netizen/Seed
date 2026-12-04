# 语料缺陷样本 v2（抽样 20 万条/语料，样本含命中上下文）

## zh  （审计 200,000 条）
| 缺陷 | 命中 | 占比 |
|---|---:|---:|
| `wechat_funnel` | 41,890 | 20.95% |
| `punct_only_line` | 28,036 | 14.02% |
| `true_truncation` | 22,718 | 11.36% |
| `contact_info` | 19,618 | 9.81% |
| `promo_line` | 5,830 | 2.92% |
| `trailing_nav` | 3,665 | 1.83% |
| `noise_ratio` | 3,662 | 1.83% |
| `md_residue` | 3,407 | 1.7% |
| `link_line` | 3,269 | 1.63% |
| `tab_or_double_ws` | 3,183 | 1.59% |
| `trailing_junk` | 2,321 | 1.16% |
| `dup_line_ratio` | 2,279 | 1.14% |
| `short_after_clean` | 2,065 | 1.03% |
| `long_run` | 1,432 | 0.72% |
| `html_entity` | 598 | 0.3% |
| `mojibake_pua` | 543 | 0.27% |
| `html_tag` | 213 | 0.11% |
| `mojibake_gbk` | 146 | 0.07% |
| `zw_chars` | 97 | 0.05% |
| `ctrl_chars` | 12 | 0.01% |

分位数：`noise` p50=0.0 p90=0.088；`dup_line` p50=0.0 p90=0.056；`cleaned_len` p50=1048 p90=3051

### zh · `true_truncation`
1. ```
全钒液流电池相当,从而进入电化学储能市场。⏎⏎相关文章:⏎邮发代号:80-732⏎联系热线:010-64519601/9602/9643⏎投稿网址:http://esst.cip.com.cn/CN/2095-4239/home.shtml
```
2. ```
9089695⏎⏎— Love about February —⏎在爱情盛开的季节,让所有美好的时光,留下五月的回忆里……⏎⏎◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆⏎关 注 │ 微 信 订阅号:chengshiyuhua│
```
3. ```
⏎江苏致邦(苏州)律师事务所⏎⏎国内游:某宝搜各地特产清单|明星都爱的小城|中国版北海道!|《夏至未至》取景地|苏州的小巷|星空蓝色荧光海|湖北恩施⏎⏎国外游:世界最美湖畔小镇|马耳他|纪念碑谷|《花儿与少年3》取景地|被"跑男"看上的国家
```
4. ```
老年,事件,热门,菩萨,听一听,舞曲,相机,铃声,好歌,好听DJ,红尘,现场,开心,流行,听书,夜听,歌单,舞曲,祝福,歌厅,浪漫,智慧,影音,场景,伤心,对唱,话题,正能量,翻唱,深情,网络,夜听,怀旧,读书,电影,金曲,催泪,音乐,新歌
```

### zh · `md_residue`
1. ```
⏎from __future__ import print_function⏎import torch⏎import numpy as np⏎# 输入一维数据⏎d = torch.tensor([1.,2.])⏎# 一维卷积核⏎f = torch.tensor([3.0,4.0])⏎# 
```
2. ```
妙地开始走背运,甚至遭遇年龄焦虑,怀疑自己能否继续靠脸吃饭......这究竟是怎么回事?他能否走出人生低谷实现自我蜕变?⏎⏎**********以下剧透预警**********⏎⏎29岁的丸谷康介在一家啤酒公司的营业部工作,开篇的场景就是他在一群记者面前游刃有余地宣传自家公司的啤酒。⏎⏎凭借着精致可
```
3. ```
们试图寻找各种解决办法,却都无疾而终。⏎⏎其实我们一直在治理的是表象,并没有找到问题的根源。⏎⏎我们并不了解自己,也并不了解对方。你说是吗?⏎⏎# 人类图是什么? #⏎⏎人类图系统是来自于高纬度的智慧。⏎⏎1987年1月3日,人类图创始人拉·乌卢·胡神奇地跟【声音】相遇。【声音】问他:你准
```
4. ```
等，极大的提高了我们的开发效率，但是，他们都有一个共同点：源代码无法直接运行，必须经过转换之后才可执行。⏎而转换代码的这个过程我们可以称之为**构建**，被用来进行构建的工具我们叫做**构建工具**，而 Webpack 便是其中的佼佼者。⏎构建工具的常规作用：⏎* 代码转换：TypeScri
```

### zh · `mojibake_gbk`
1. ```
国网 璇村埌杩欓噷锛岄椈浜哄€惧煄婊¤劯鏃犲鐨勬憞浜嗘憞澶撮亾锛氣€滀絾璋佺煡閬撳氨绠楁槸鎴戞壘浜嗗綋鍓嶈繖涓笘鐣屼笂鏈€鎿呴暱鐐煎埗涓硅嵂鐨勪汉锛屼篃鐐煎埗涓嶅嚭閫犲寲浠欎腹銆傗€濆鏄庤繙瑙佺Е妤氭涓轰簡鎴戜笉鎯滃拰浠栦滑澶忓缈昏劯锛屽湪鍙堝鍙堟仺涔嬩笅灏辩洿鎺ヤ笅杈句簡鍛戒护锛岃
```
2. ```
潵鍙戝睍鍛借繍銆傚洜涓哄彧鏈夌粍缁囧伐浣滄敼闈╁ソ锛屽彂灞曞ソ锛屾墠鑳戒繚璇佹箹鍗楃殑鍩烘湰鐜板疄瑙勮寖锛屼繚璇佸叏鐪佸湪鎬濇兂缁勭粐灞傞潰涓嶈秺杞?紝濡傛?锛屼究鑳戒负婀栧崡鍏朵粬鏂归潰鐨勫叏闈㈠彂灞曪紝鎻愪緵婧愭簮涓嶆柇鐨勫疄闄呭姩鍔涖€偂Ⅻ/span>⏎。⏎。⏎彩票997大发怎
```
3. ```
紝蹇呴』鍧氬喅鎽掑純鈥滃勾鍏崇患鍚堝緛鈥濈殑鎳掓斂鎬濇兂鍜岃?涓猴紝搴旀敹鎷惧ソ蹇冩儏锛岃皟鏁村ソ鎯呯华锛屾妸绮惧姏杞?Щ鍒板伐浣滀笂鏉ワ紝涓嶈兘鍥犵柌鎯?€屾兌鎯跺害鏃ワ紝鏇翠笉鑳芥姳鈥滅梾鈥濅笂闃碉紝璁┾€滃勾鍏崇患鍚堝緛鈥濇垚涓哄共閮ㄤ綔椋庢叺鎳掔殑鍊熷彛锛涘彧鏈夌墷璁颁娇鍛姐
```
4. ```
姝や箣涓婃垜浠殑鍥㈤槦浼氭湁鏇撮珮鐨勭洰鏍囷紝甯屾湜鑳藉鎺ㄥ姩MAU锛堟湀娲昏穬鐢ㄦ埛鏁帮級鐨勫姞閫熷闀裤€傗€潁⏎铔嬬櫧璐ㄦ槸瀵规姉楗ラタ鐨勪竴鎶婂ソ鎵嬨€傜敱浜庤泲鐧借川鍒瀛愯緝澶э紝鍦ㄤ綋鍐呮秷鍖栧拰浠ｈ阿闇€瑕佽緝闀跨殑鏃堕棿锛屾墍浠ヨ兘鎻愪緵闀挎椂闂寸殑楗辫吂鎰熴€備笉浠呭
```

### zh · `html_entity`
1. ```
中有一个粒子处于  ，有一个处于  等等。现在探讨此基矢的正交归一化问题，取任一基左矢有： 则有内积：对于此内积，若在选定的某一P排列后对P&#39;进行排列，则最终总能通过对对应态的对换找到相同的项共n！个，从而去掉P&#39;的求和，并消掉一个n！因子（详细见《高等量子力学》喀兴林p4
```
2. ```
常的人群中的比例。⏎⏎✨ 小知识:什么是BMI?⏎⏎BMI叫做「身体质量指数」,计算方式是体重(kg)/身高(m)²。⏎⏎●18.5≤BMI&lt;24时,代表正常;⏎●24≤BMI<28时表示超重;⏎●BMI≥28表示肥胖。⏎2018年一项对深圳市成年居民的研究显示,在可用的10043
```
3. ```
,并用padj表示。⏎⏎3⏎胃和肠道微生物的功能富集谱⏎⏎图6. 高盐度和低盐度条件下泥蟹肠道菌群KEGG通路的显著相对丰度差异(padj &lt; 0.01)。框表示四分位数范围(25-75%),内带表示中位数。须显示1.5×上或下四分位数与实线相连。采用DESeq进行Pearson相
```
4. ```
8月,这里便凉风阵阵。到处可见瀑布、溪流、山涧等,花样繁多。水质很好,清可见底,沁凉冰爽;还可以一样一样挑战铁索桥、玻璃栈道、索道等……⏎⏎&lt;导航信息&gt;⏎雁荡山风景名胜区⏎浙江省温州市乐清市雁荡镇响岭头村⏎⏎瓯海泽雅风景区⏎⏎泽雅,倚靠崎云山脉、地势西高东低,众多蜿蜒曲折的溪
```

### zh · `trailing_nav`
1. ```
2023年9月15日 ... —END— ... 点击下方名片,关注【江苏文媒之恋】公众号 ... 免责声明:文章相关版权属于原著作权人,若您认为此文不宜被收录供大家免费阅读,请给我们留言,我们收到通知后,会立即将您的作品从本公众号删除。
```
2. ```
本次活动,扫描海报二维码 ... 后台回复数字"22" ... ↓参与助力活动即可领取↓ ... 回复"22"赶紧领资料吧↑↑↑
```
3. ```
重播:周一至周五晚上:22:00 ... 次日中午重播:12:35 ... 扫码关注官方视频号 ... 更多精彩等待你发现
```
4. ```
面试真题|快上课了,你忘记带教案了,怎么办? ... 赞赏 ... 长按二维码向我转账 ... 受苹果公司新规定影响,微信 iOS 版的赞赏功能被关闭,可通过二维码转账支持公众号。
```

### zh · `short_after_clean`
1. ```
《铁剂在慢性肾脏病贫血患者中应用的临床实践指南》精读——铁状态的目标⏎点击上方关注我们CKD患者SF＞100μg/L时，通常骨髓铁储备充足。HD患者因存在透析相关管路失血、长期抗凝增加消化道慢性失血等，每年失铁量约1～3g，故铁代谢靶目标高于NDD-CKD及PD患者。CKD患者长
```
2. ```
六年级：期中测试卷2（培优）⏎关注小初数学题分享试题 学习方法 解题技巧期中综合测试卷一、填空题。（每空1分，共23分）1．我国数学家刘徽把表示两个相反意义的量分别叫做正数和负数，他用红色的算筹表示正数，黑色的算筹表示负数。如果上车的8位乘客用8根红色算筹表示，记作（），那么5根
```
3. ```
核磁共振波谱法 (n clear magnetic resonance,简写为nmr)与紫外吸收光谱、红外吸收光谱、质谱被人们称为“四谱“,是 对各种有机和无机物的成分、结构进行定性分析的最强有力的工具之一，亦可进行定量分析。 原理 在强磁场中，某些元素的原子核和电子能量本身所具
```
4. ```
教育是海淀的“金名片“"命根子“。海淀区学生数量多、学校类型多、教育质量高。在这背后，有一群默默的专业支持者，因为爱，他们无私奉献，因为担当，他们创新发展，他们有一个共同的名字-教研员。为展示海淀教研员与时俱进的专业风采，彰显海淀进校开拓进取的精神风貌，增进教研同行的交流，激励进
```

## en  （审计 200,000 条）
| 缺陷 | 命中 | 占比 |
|---|---:|---:|
| `true_truncation` | 39,739 | 19.87% |
| `wechat_funnel` | 11,092 | 5.55% |
| `contact_info` | 3,261 | 1.63% |
| `trailing_junk` | 1,286 | 0.64% |
| `noise_ratio` | 1,242 | 0.62% |
| `md_residue` | 812 | 0.41% |
| `trailing_nav` | 627 | 0.31% |
| `short_after_clean` | 393 | 0.2% |
| `mojibake_latin1` | 391 | 0.2% |
| `html_tag` | 248 | 0.12% |
| `punct_only_line` | 245 | 0.12% |
| `long_run` | 219 | 0.11% |
| `tab_or_double_ws` | 32 | 0.02% |
| `dup_line_ratio` | 9 | 0.0% |
| `html_entity` | 7 | 0.0% |
| `mojibake_pua` | 7 | 0.0% |
| `zw_chars` | 1 | 0.0% |

分位数：`noise` p50=0.0 p90=0.0；`dup_line` p50=0.0 p90=0.0；`cleaned_len` p50=1992 p90=6299

### en · `true_truncation`
1. ```
ng company, external environment of direct impact, external environment of indirect impact, PEST-analysis, SWOT-analysis
```
2. ```
hese issues and prolong the lifespan of your roof.⏎Why Roofing Contractors Overlook The Importance of Attic Ventilation:
```
3. ```
oy the Full Version.⏎- Please share it. Sharing is Always Caring!⏎If you want a fast download then click here: IDM Crack
```
4. ```
gating kindergarten: a guide for parents. Check out this kindergarten reading list: Summer Reading list for Kindergarten
```

### en · `md_residue`
1. ```
many from fully matured grapes without the addition of extra sugar.⏎- [New Eng.](chiefly Rhode Island and Southern Massachusetts). a milk shake made with ice cream.⏎- [Archaic.]a small room.⏎- [Obs.]
```
2. ```
 ANTIOXIDANT⏎MIC + ROCOS + MIC = MICROCOSMIC⏎- The times are the same.⏎# Name Artist⏎1. Ada Monet⏎2. Eileen Constable⏎3. Jenny Van Gogh⏎4. Vera 
```
3. ```
est points the algorithm considers while creating decision boundaries.⏎# Import necessary modules from sklearn.neighbors import KNeighborsClassi
```
4. ```
Tylenol) as directed.⏎Suggested foods to eat after Root Canal Therapy⏎**milkshake **mashed potatoes **ice cream⏎**refried beans **yogurt **oatmeal⏎**apple
```

### en · `mojibake_latin1`
1. ```
 para bajar de peso clorhidrato de a mecanismo de accion. Hvor meget mÃ¥ man tage and exercise side effects initial combination of linagliptin
```
2. ```
rays, the research team (consisting of the two PhD students, Andreas BÃ¸ggild and Nicholas Sofos, and associate professor Ditlev E. Brodersen)
```
3. ```
ed projects and plan an implementation order for them.⏎For this task:⏎Â· Identify Projects,⏎Â· Order Projects,⏎Â· Develop Project Outlines.⏎Li
```
4. ```
e F water, 30 seconds at 130 degrees F, 5 seconds at 140 degrees F, 1 Â½ seconds at 150 degrees F, and Â½ second at 160 degrees F. The severit
```

### en · `html_entity`
1. ```
 Control Source: Office of the Clerk of the House of Representatives, &quot;Party Divisions&quot; at www.clerk .house.gov/art_history/house_histor
```
2. ```
arch Foundation and the Department of Science and Technology.⏎May, J. &#8220;Smoke and Mirrors&#8221; The science of poverty measurement and its ap
```
3. ```
agram Site within Water Cycle Diagram For Middle School⏎Free Adorable &quot;water Cycle Foldable&quot; Plus Vocabulary Sheets, Free in Water Cycle
```
4. ```
y and cannot be stopped. There are two main types of lymphoma, Hodgkin&#8217;s and non-Hodgkin&#8217;s. Non-Hodgkin&#8217;s lymphoma is called⏎Lymp
```

### en · `trailing_nav`
1. ```
Abstract Share this page ... Abstract The existing inexact optimization methods based on interval-parameter linear programming can hardly ad
```
2. ```
Necessary /Functional Cookies ... The absolutely necessary cookies are essential for the proper operation of the website. These cookies allo
```
3. ```
SPC Knowledge Base Sign-up ... Click here to sign up for our FREE monthly publication, featuring SPC and other statistical topics, case stud
```
4. ```
|Abstract:||The Primary Vision is an attempt to reach an understanding of the work of Laura (Riding) Jackson, long considered by the majorit
```

### en · `short_after_clean`
1. ```
Author(s): Tan Q, Huang GH, Cai YP⏎Abstract Share this page⏎Abstract The existing inexact optimization methods based on interval-parameter l
```
2. ```
Necessary /Functional Cookies⏎The absolutely necessary cookies are essential for the proper operation of the website. These cookies allow yo
```
3. ```
A sunfleck is basically a bright spot or dapple of light. The term is frequently used in an ecological context to describe bright spots of l
```
4. ```
Analytic characterizations of Mazur's intersection property via convex functions⏎- 数学科学－已发表论文⏎In this paper, we present analytical character
```
