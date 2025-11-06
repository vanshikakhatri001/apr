import pandas as pd
from mlxtend.frequent_patterns import apriori,association_rules
from mlxtend.preprocessing import TransactionEncoder

dataset=[
    ['milk','bread','eggs','jam'],
    ['milk','bread','eggs'],
    ['milk','bread'],
    ['bread','jam'],
    ['milk','bread','flour'],
    ['eggs','jam'],
    ['flour','bread','jam']
    ]

#convert to df
te=TransactionEncoder()
te_ary=te.fit(dataset).transform(dataset)
df=pd.DataFrame(te_ary,columns=te.columns_)

print("Transaction Dataset:")
print(df)

#apriori
frequent_itemsets= apriori(df,min_support=0.4,use_colnames=True)
print("\nFrequent itemsets:")
print(frequent_itemsets)

#association rule
rules=association_rules(frequent_itemsets,metric="lift",min_threshold=1)
print("\nAssociation rules:")
print(rules[['antecedents','consequents','lift','confidence','support']])

    
