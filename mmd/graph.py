import pandas as pd
import matplotlib.pyplot as plt
plt.rc('font', family='Times New Roman')



file_path = 'D:/desktop/ccc.xlsx'
df = pd.read_excel(file_path)

a=df.iloc[:, 1]
b=df.iloc[:, 2]
c=df.iloc[:, 3]
d=df.iloc[:, 4]
e=df.iloc[:, 5]
f=df.iloc[:, 0]

plt.rcParams['text.usetex'] = True
plt.rcParams['text.latex.preamble'] = r'\usepackage{helvet} \renewcommand{\familydefault}{\sfdefault} \usepackage{sfmath}'


plt.figure(figsize=(8,6))
plt.plot(f,a, '#EE2928', label='H$_2$O+ZIF-67+TMB')
plt.plot(f,b, '#A55BA4', label='H$_2$O+ABTs+H$_2$O$_2$')
plt.plot(f,c, '#6DBD44', label='H$_2$O+ZIF-67+ABTs')
plt.plot(f,d, 'b',  label='H$_2$O+ZIF-67+ABTs+H$_2$O$_2$')
plt.plot(f,e, '#64C9D4',  label='H$_2$O+ZIF-67+TMB+H$_2$O$_2$')

plt.ylim(0, 0.3)
plt.xlim(400, 700)

plt.ylabel('Absorbance(a.u.)', fontsize=24)
plt.xlabel('Wavelength(nm)', fontsize=24)
plt.xticks(fontsize=24)
plt.yticks(fontsize=24)
plt.legend(loc='upper right', fontsize=18, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=24)
plt.tight_layout()
plt.savefig('D:/desktop/figure.svg', dpi=300, bbox_inches='tight')



plt.show()