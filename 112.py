import turtle
import math


def draw_cat():
    # 设置画布和初始参数
    screen = turtle.Screen()
    screen.title("可爱的猫咪")
    screen.bgcolor("#f0f0f0")

    # 创建绘图对象
    cat = turtle.Turtle()
    cat.speed(3)  # 绘图速度，1最慢，10最快
    cat.pensize(3)
    cat.color("#333333")

    # 绘制头部
    cat.penup()
    cat.goto(0, -150)
    cat.pendown()
    cat.begin_fill()
    cat.circle(150)  # 头部是一个圆形
    cat.fillcolor("#ffd7b5")  # 浅棕色
    cat.end_fill()

    # 绘制耳朵
    def draw_ear(x, y):
        cat.penup()
        cat.goto(x, y)
        cat.pendown()
        cat.begin_fill()
        cat.fillcolor("#ffd7b5")
        for _ in range(3):
            cat.forward(70)
            cat.left(120)
        cat.end_fill()

    # 左耳
    draw_ear(-80, 50)
    # 右耳
    draw_ear(80, 50)

    # 耳朵内侧
    def draw_ear_inner(x, y):
        cat.penup()
        cat.goto(x, y)
        cat.pendown()
        cat.begin_fill()
        cat.fillcolor("#ffb3ba")  # 粉色
        for _ in range(3):
            cat.forward(40)
            cat.left(120)
        cat.end_fill()

    # 左内耳
    draw_ear_inner(-70, 70)
    # 右内耳
    draw_ear_inner(70, 70)

    # 绘制眼睛
    def draw_eye(x, y):
        # 白色部分
        cat.penup()
        cat.goto(x, y)
        cat.pendown()
        cat.begin_fill()
        cat.fillcolor("white")
        cat.circle(30)
        cat.end_fill()

        # 黑色部分
        cat.penup()
        cat.goto(x, y + 10)
        cat.pendown()
        cat.begin_fill()
        cat.fillcolor("black")
        cat.circle(15)
        cat.end_fill()

        # 高光
        cat.penup()
        cat.goto(x - 10, y + 20)
        cat.pendown()
        cat.begin_fill()
        cat.fillcolor("white")
        cat.circle(5)
        cat.end_fill()

    # 左眼
    draw_eye(-50, 20)
    # 右眼
    draw_eye(50, 20)

    # 绘制鼻子
    cat.penup()
    cat.goto(0, -10)
    cat.pendown()
    cat.begin_fill()
    cat.fillcolor("#ffb3ba")
    cat.circle(10)
    cat.end_fill()

    # 绘制嘴巴
    cat.penup()
    cat.goto(0, -10)
    cat.pendown()
    cat.right(90)
    cat.forward(20)
    cat.left(45)
    cat.forward(15)
    cat.penup()
    cat.goto(0, -30)
    cat.pendown()
    cat.right(90)
    cat.forward(15)

    # 绘制胡须
    def draw_whiskers(x, y, angle):
        cat.penup()
        cat.goto(x, y)
        cat.pendown()
        cat.setheading(angle)
        cat.forward(60)

    # 左胡须
    draw_whiskers(-10, -5, 180)
    draw_whiskers(-10, -15, 160)
    draw_whiskers(-10, -25, 200)

    # 右胡须
    draw_whiskers(10, -5, 0)
    draw_whiskers(10, -15, 20)
    draw_whiskers(10, -25, 340)

    # 隐藏画笔
    cat.hideturtle()

    # 保持窗口打开
    screen.mainloop()


if __name__ == "__main__":
    draw_cat()
