# 边缘清理策略验证

## 填空括号必须保留
- 判定：`keep`
- 输入：`如果上车的8位乘客用8根红色算筹表示，记作（），那么5根黑色算筹表示（）。`
- 输出：`如果上车的8位乘客用8根红色算筹表示，记作（），那么5根黑色算筹表示（）。`

## 英文单词不得截断
- 判定：`keep`
- 输入：`These printable letters can be easily downloaded and printed at home.`
- 输出：`These printable letters can be easily downloaded and printed at home.`

## 正文里的通用词不得删
- 判定：`keep`
- 输入：`It is available for free download if you want to use it for non-commercial use.`
- 输出：`It is available for free download if you want to use it for non-commercial use.`

## 行首导流要切掉
- 判定：`drop`
- 输入：`点击上方关注我们CKD患者SF＞100μg/L时，通常骨髓铁储备充足。`
- 输出：`点击上方关注我们CKD患者SF＞100μg/L时，通常骨髓铁储备充足。`

## 括号后缀要切掉
- 判定：`drop`
- 输入：`"妈妈,爸爸圆滚滚的肚子里,也有个小宝宝吗?"(文末开奖)`
- 输出：`"妈妈,爸爸圆滚滚的肚子里,也有个小宝宝吗?"(文末开奖)`

## 纯导流行要丢弃
- 判定：`drop`
- 输入：`点击上方蓝字「菜妈和钱爸」→主页右上角菜单栏→设为星标`
- 输出：`点击上方蓝字「菜妈和钱爸」→主页右上角菜单栏→设为星标`

## 署名行要丢弃
- 判定：`drop`
- 输入：`设计:J|编辑:shiyun|撰文:菜妈`
- 输出：`设计:J|编辑:shiyun|撰文:菜妈`

## 正文段落要保留
- 判定：`keep`
- 输入：`两周前带娃们去太阳岛玩水,弟弟趴在泳圈里问了我一个灵魂拷问:`
- 输出：`两周前带娃们去太阳岛玩水,弟弟趴在泳圈里问了我一个灵魂拷问:`


**全部断言通过**
