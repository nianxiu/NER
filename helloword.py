# name="传智播客"
# stock_price=19.99
# stock_code="003032"
# stock_price_daily_growth_factor = 1.2
# growth_days = 7
# final_price=stock_price * (stock_price_daily_growth_factor ** growth_days)
# user_type1="sssvip"
# user_type2="lllvip"
# user_name=input("请输入用户名:")
# user_password=input("请输入密码:")
# if(user_password=="123456"):
#     print("您是%s"%(user_type1))
# else:
#     print( "验证失败，您是%s"%(user_type2))
#
# print(f"公司:{name}, 股票代码:{stock_code},当前股价: {stock_price}")
# print("每日增长系数是%.2f,经过%d天的增长后，股价到达了：%.2f"%(stock_price_daily_growth_factor,growth_days,final_price))
#
# print("欢迎")
# age=int(input("请输入你的年纪"))
# if age>=18:
#     print("您已成年")
# else:
#     print("未成年")

# i=1
#
# while i<=9:
#     j=1
#     while j<=i:
#         print(f'{j}*{i}={i*j}\t',end='')
#         j=j+1
#     print()# 换行
#     i=i+1
#
# count=0
# str="itheima is a brand of itcast"
# for i in str:
#      if i == 'a':
#          count=count+1
# print(count)


# age=[21,25,21,23,22,20]
# print(age)
# age.append(31)
# print(age)
# age.extend([29,33,30])
# print(age)
# #one=age.pop(0)
# one=age[0]
# print(one)
# print(age[-1])
# print(age.index(31))

# list=[1,2,3,4,5,6,7,8,9,10]
# key=[]
# # for i in list:
# #     if(i%2==0) :
# #         key.append(i)
#
# index=0
# while index<len(list):
#     if list[index]%2==0:
#         key.append(list[index])
#     index+=1
#
# print(key)

# tup=('zou',11,['football','music'])
# print(tup.index(11))
# print(tup[0])
# aihao=tup[2]
# print(aihao)
# aihao.remove('football')
# aihao.append('music')
# print(aihao)
# print(tup)


# str='itheima itcast boxuegu'
# print(str)
# print(len(str))
# print(str.count('it'))
# newstr=str.replace(' ','|')
# print(newstr)
# list=newstr.split('|')
# print(list)

# str="万过薪月，员序程马黑来，nohtyP学"
# newstr=str[5:10:1]
# print(newstr)
# newstr1=newstr[::-1]
# print(newstr1)

# myset=set()
# mylist=['黑马程序员','传智播客','黑马程序员','传智播客','itheima','itcast','itheima','itcast','best']
# for i in mylist:
#     myset.add(i)
# print(myset)