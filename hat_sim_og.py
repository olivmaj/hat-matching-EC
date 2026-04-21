import numpy as np

def simulate_party(n_guests, p_max):

     #assign hat values and stealing probabilities
    hat_values = np.random.uniform(0, 1, n_guests)
    steal_probs = np.random.uniform(0, p_max, n_guests)
    
    available_hats = list(range(n_guests))
    correct_hat_count = 0
    
    for i in range(n_guests):
        curr_hat_val = hat_values[i]
        
        #does guest steal 
        steal = np.random.random() < steal_probs[i]
    
        #find hats with higher ratings than curr
        better_hats = [h for h in available_hats if hat_values[h] > curr_hat_val]
        
        chosen_hat = None
        
        if steal and better_hats:
            #pick uniformly from better hats
            chosen_hat = np.random.choice(better_hats)
        else:
            #pick random hat
            chosen_hat = np.random.choice(available_hats)
            
        #check for correct hat
        if chosen_hat == i:
            correct_hats += 1
            
        #remove hat that was chosen
        available_hats.remove(chosen_hat)
        
    return correct_hats

def run(trials, n_guests, p_max):
    results = [simulate_party(n_guests, p_max) for _ in range(trials)]
    return results


results = run(10000, 10000, 1.0)
mean = np.mean(results)
var = np.var(results)
print(f"Expected number of people with correct hats: {mean:.4f}")
print(f"Variance: {var:.4f}")   