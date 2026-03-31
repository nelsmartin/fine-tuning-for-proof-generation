#%%
from DataExtraction import extract_theorems


# data = extract_theorems(repo="/Users/nelsmartin/Lean/RL-Testbed/", pp_all=False)
# for theorem in data:
#     print("name: ", theorem["name"])
#     print("type: ", theorem["type"])
#     print("proof term: ", theorem["proof_term"])


"""
test_theorems = [t for t in all_theorems if t["name"].startswith("MiniF2F.Test.")]                 
  valid_theorems = [t for t in all_theorems if t["name"].startswith("MiniF2F.Valid.")]
"""
#%%
all_theorems = extract_theorems(repo="/Users/nelsmartin/Lean/RL-Testbed/", pp_all=False)                       




#%%


for theorem in all_theorems:
    print("name: ", theorem["name"])
    print("type: ", theorem["type"])
    print("proof term: ", theorem["proof_term"])

# %%
