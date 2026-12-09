#practice

def discounted_retrun(rewards, gamma):
    G_0 =  0.0
    for t in range(len(rewards)):
        power = 1
        for i in range(t):
            if t >= 1:
                power = power * gamma
            else:
                power = 1
            #print("t = ", t)
            #print("i = ", i)
            #print("power = ", power)
            
        G_0 = G_0 + power * rewards[t]
        #print("G_t = ", G_t)
        #print("t = ", t)
        #print("rewards[t]", rewards[t])
    return G_0

def all_returns(rewards, gamma):
    G_t_list = []
    for t in range(len(rewards)):
         rrewards = rewards
         G_x = discounted_retrun(rrewards, gamma)
         G_t_list.append(G_x)
         rrewards.pop(0)
    return G_t_list

rewards = [1.0, 1.0, 0.0, 2.0]
gamma1 = 0.9
gamma2 = 0.5
y1 = discounted_retrun(rewards, gamma1)
yy1 = all_returns(rewards, gamma1)
print(rewards)
y2 = discounted_retrun(rewards, gamma2)
print(y1)
print(yy1)
print(yy1[0])
print(y2)
