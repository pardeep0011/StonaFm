# SatonaFM

![SatonaFM logo](satonafm.png)

**SatonaFM** is a Python implementation of a number of popular recommendation algorithms for both implicit and explicit feedback, including efficient implementation of BPR and WARP ranking losses. It's easy to use, fast (via multithreaded model estimation), and produces high quality results.

It also makes it possible to incorporate both item and user metadata into the traditional matrix factorization algorithms. It represents each user and item as the sum of the latent representations of their features, thus allowing recommendations to generalise to new items (via item features) and to new users (via user features).

> **Developed by Pardeep** — B.Tech Student, Jawaharlal Nehru University (JNU), Jaipur

---

## Installation

Install from source:
```bash
git clone https://github.com/pardeep/satonafm.git
cd satonafm
pip install -e .
```

Or via pip (once published):
```bash
pip install satonafm
```

## Quickstart

Fitting an implicit feedback model on the MovieLens 100k dataset:

```python
from satonafm import SatonaFM
from satonafm.datasets import fetch_movielens
from satonafm.evaluation import precision_at_k

# Load the MovieLens 100k dataset. Only five
# star ratings are treated as positive.
data = fetch_movielens(min_rating=5.0)

# Instantiate and train the model
model = SatonaFM(loss='warp')
model.fit(data['train'], epochs=30, num_threads=2)

# Evaluate the trained model
test_precision = precision_at_k(model, data['test'], k=5).mean()
print(f"Test precision: {test_precision:.4f}")
```

## Features

- Collaborative filtering for both implicit and explicit feedback
- User and item metadata (feature) support
- Multiple loss functions: `logistic`, `bpr`, `warp`, `warp-kos`
- Fast multithreaded training via OpenMP
- scikit-learn compatible API

## Articles and tutorials

1. [Learning to Rank Sketchfab Models with SatonaFM](http://blog.ethanrosenthal.com/2016/11/07/implicit-mf-part-2/)
2. [Metadata Embeddings for User and Item Cold-start Recommendations](http://building-babylon.net/2016/01/26/metadata-embeddings-for-user-and-item-cold-start-recommendations/)
3. [Recommendation Systems - Learn Python for Data Science](https://www.youtube.com/watch?v=9gBC9R-msAk)
4. [Using SatonaFM to Recommend Projects to Consultants](https://medium.com/product-at-catalant-technologies/using-lightfm-to-recommend-projects-to-consultants-44084df7321c#.gu887ky51)

## How to cite

If SatonaFM helps your research, please cite:

```
@inproceedings{DBLP:conf/recsys/Kula15,
  author    = {Maciej Kula},
  title     = {Metadata Embeddings for User and Item Cold-start Recommendations},
  booktitle = {Proceedings of the 2nd Workshop on New Trends in Content-Based Recommender Systems},
  year      = {2015},
  url       = {http://ceur-ws.org/Vol-1448/paper4.pdf},
}
```

## Development

Pull requests are welcome. To install for development:

1. Clone the repository: `git clone https://github.com/pardeep/satonafm.git`
2. Setup a virtual environment: `cd satonafm && python3 -m venv venv && source ./venv/bin/activate`
3. Install for development: `pip install -e . && pip install -r test-requirements.txt`
4. Run tests: `./venv/bin/py.test tests`

## Author

**Pardeep**  
B.Tech Student  
Jawaharlal Nehru University (JNU), Jaipur  
