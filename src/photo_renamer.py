import os
path = './new_pics/'
i = 0
for filename in os.listdir(path):
    os.rename(os.path.join(path,filename), os.path.join(path,'photo'+str(i)+'.jpg'))
    i = i +1