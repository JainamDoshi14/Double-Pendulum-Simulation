import numpy as np
from scipy.integrate import odeint
import sympy as sm

t = sm.symbols("t")
m_1,m_2,g = sm.symbols("m_1 m_2 g", positive=True)

the1,the2 = sm.symbols(r'\theta_1, \theta_2',cls=sm.Function)

the1 = the1(t)
the2 = the2(t)

x1 = sm.sin(the1) #Assuming l1=l2=1
y1 = -sm.cos(the1)

x2 = x1 + sm.sin(the2)
y2 = y1 - sm.cos(the2)

the1_d = sm.diff(the1, t)
the1_dd = sm.diff(the1_d, t)

x1_d = sm.diff(x1,t)
y1_d = sm.diff(y1,t)

the2_d = sm.diff(the2, t)
the2_dd = sm.diff(the2_d, t)

x2_d = sm.diff(x2,t)
y2_d = sm.diff(y2,t)

K_1 = 0.5 * m_1 * ((x1_d)**2 + (y1_d)**2)
K_2 = 0.5 * m_2 * ((x2_d)**2 + (y2_d)**2)

P_1 = m_1 * g * y1
P_2 = m_2 * g * y2

L = (K_1 + K_2) - (P_1+P_2)


#Lagrange Equation

LE1 = sm.diff(sm.diff(L,the1_d), t) - sm.diff(L, the1)
LE2 = sm.diff(sm.diff(L,the2_d), t) - sm.diff(L, the2)
LE1 = LE1.simplify()
LE2 = LE2.simplify()


solution = sm.solve([LE1, LE2], the1_dd, the2_dd)
LEF1 = sm.lambdify((the1,the2,the1_d,the2_d,t,m_1,m_2,g), solution[the1_dd])
LEF2 = sm.lambdify((the1,the2,the1_d,the2_d,t,m_1,m_2,g), solution[the2_dd])
#If we give values in LEF1, it will give us the numerical solution

#Initial conditions and constraints
ini_cond = [10,0,1,0] #Angle_1, Velocity_1, Angle_2. Velocity_2
m1_val= 10
m2_val = 2
g_val = .81

def systemOfODEs(y, t, m_1, m_2, g):
    the1,the1_d,the2,the2_d = y
    the1_dd = LEF1(the1,the2,the1_d,the2_d,t,m_1,m_2,g)
    the2_dd = LEF2(the1,the2,the1_d,the2_d,t,m_1,m_2,g)
    return [the1_d, the1_dd, the2_d, the2_dd]

time_points = np.linspace(0,40,1001)

#Solves system of ODEs
solution = odeint(systemOfODEs, ini_cond, time_points, args=(m1_val, m2_val, g_val))

the1_sol = solution[:,0]
the1_d_sol = solution[:,1]

the2_sol = solution[:,2]
the2_d_sol = solution[:,3]


x1_pendulum = np.sin(the1_sol)
y1_pendulum = -np.cos(the1_sol)

x2_pendulum = x1_pendulum + np.sin(the2_sol)
y2_pendulum = y1_pendulum - np.cos(the2_sol)



import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def update(frame):
    pendulum1.set_data([0, x1_pendulum[frame]], [0, y1_pendulum[frame]])
    mass1.set_data([x1_pendulum[frame]], [y1_pendulum[frame]])

    pendulum2.set_data([x1_pendulum[frame], x2_pendulum[frame]], [y1_pendulum[frame], y2_pendulum[frame]])
    mass2.set_data([x2_pendulum[frame]], [y2_pendulum[frame]])

    return pendulum1, mass1, pendulum2, mass2

fig, ax = plt.subplots()
ax.set_xlim(-2.5,2.5)
ax.set_ylim(-2.5,1)

pendulum1, = ax.plot([0, x1_pendulum[0]], [0,y1_pendulum[0]], lw=2)
pendulum2, = ax.plot([x1_pendulum[0], x2_pendulum[0]], [y1_pendulum[0],y2_pendulum[0]], lw=2)

mass1, = ax.plot([x1_pendulum[0]], [y1_pendulum[0]], 'o', markersize = 4*int(m1_val) + 1, color='red' )

mass2, = ax.plot([x2_pendulum[0]], [y2_pendulum[0]], 'o', markersize = 4*int(m2_val) + 1, color='red' )

animation = FuncAnimation(fig, update, frames=len(time_points), interval=25, blit=True)
plt.grid()
plt.show()