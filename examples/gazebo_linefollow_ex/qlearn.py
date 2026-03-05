import random
import pickle
import csv
import os


class QLearn:
    def __init__(self, actions, epsilon, alpha, gamma):
        self.q = {}
        self.epsilon = epsilon  # exploration constant
        self.alpha = alpha      # discount constant
        self.gamma = gamma      # discount factor
        self.actions = actions

        self.best_reward = float("-inf")

    def loadQ(self, filename):
        '''
        Load the Q state-action values from a pickle file.
        '''
        
        # TODO: Implement loading Q values from pickle file.
        if os.path.exists(filename):
            data = pickle.load(open(filename,'rb'))
            self.q = data["q"]
            self.best_reward = data["best_reward"]

            print("Loaded file: {}".format(filename+".pickle"))
        else:
            print("No previous policy. Start from scratch")

    def saveQ(self, filename, episode_reward):
        '''
        Save the Q state-action values in a pickle file.
        '''
        # TODO: Implement saving Q values to pickle and CSV files.
        if episode_reward>self.best_reward:
            self.best_reward = episode_reward

            data = {
                "q": self.q,
                "best_reward": self.best_reward
            }

            pickle.dump(data,open(filename,'wb'))

            csv_write = csv.writer(open(filename+'.csv','w', newline=''))
            csv_write.writerow(['state','action','q'])
            for(state,action),q_val in self.q.items():
                csv_write.writerow([state,action,q_val])

            print("Wrote to file: {}".format(filename+".pickle"))
        

    def getQ(self, state, action):
        '''
        @brief returns the state, action Q value or 0.0 if the value is 
            missing
        '''
        return self.q.get((state, action), 0.0)

    def chooseAction(self, state, return_q=False):
        '''
        @brief returns a random action epsilon % of the time or the action 
            associated with the largest Q value in (1-epsilon)% of the time
        '''
        # TODO: Implement exploration vs exploitation
        #    if we need to take a random action:
        #       * return a random action
        #    else:
        #       * determine which action has the highest Q value for the state 
        #          we are in.
        #       * address edge cases - what if 2 actions have the same max Q 
        #          value?
        #       * return the action with highest Q value
        #
        # NOTE: if return_q is set to True return (action, q) instead of
        #       just action

        # THE NEXT LINES NEED TO BE MODIFIED TO MATCH THE REQUIREMENTS ABOVE
        state = tuple(state)

        if random.random()<self.epsilon:
            action = random.choice(self.actions)
            q_val = self.getQ(state, action)

        else:
            possible_q = {}
            for a in self.actions:
                possible_q[a] = self.getQ(state,a)

            max_q = max(possible_q.values())

            best_actions = [a for a, q in possible_q.items() if q == max_q]

            #handles edge case
            action = random.choice(best_actions)

            q_val = max_q

            
        if return_q:
            return action,q_val

        return action

    def learn(self, state1, action1, reward, state2):
        '''
        @brief updates the Q(state,value) dictionary using the bellman update
            equation
        '''
        # TODO: Implement the Bellman update function:
        #     Q(s1, a1) += alpha * [reward(s1,a1) + gamma* max(Q(s2)) - Q(s1,a1)]
        # 
        # NOTE: address edge cases: i.e. 
        # 
        # Find Q for current (state1, action1)
        # Address edge cases what do we want to do if the [state, action]
        #       is not in our dictionary?
        # Find max(Q) for state2
        # Update Q for (state1, action1) (use discount factor gamma for future 
        #   rewards)

        state1 = tuple(state1)
        state2 = tuple(state2)

        current_q = self.getQ(state1,action1)

        #possible future rewards
        future_q = []
        for a in self.actions:
            future_q.append(self.getQ(state2,a))

        #best future reward
        max_future_q= max(future_q)

        #bellman calc
        current_q += self.alpha*(reward+self.gamma*max_future_q-current_q)


        # THE NEXT LINES NEED TO BE MODIFIED TO MATCH THE REQUIREMENTS ABOVE

        self.q[(state1,action1)] = current_q
