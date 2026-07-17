# Fashion Search Engine Assessment
A dual-stream information retrieval pipeline to handle natural language search queries (text-to-image) over fashion dataset (Fashionpedia).
It tries to separate the local fashion attributes from the global semantic context, which results in a better result then normal CLIP applications using Marqo/marqo-fashionSigLIP (https://huggingface.co/Marqo/marqo-fashionSigLIP).

# Results

|Attribute Queries|
|---|
|"a person wearing a v-neck t-shirt and denim shorts."|
|![](imgs/results/attribute_01.png)|
|“A woman wearing a wedding gown.”|
|![](imgs/results/attribute_02.png)|

|Contextual / Place Queries|
|---|
|“Outdoor attire in a natural setting.”|
|![](imgs/results/contextual_02.png)|
|"elegant evening wear on a fashion runway."|
|![](imgs/results/contextual_01.png)|

|Semantic Queries|
|---|
|"a woman dressed in layers, including a coat and scarf, walking on a city sidewalk."|
|![](imgs/results/semantic_01.png)|
|"a person sitting on a couch wearing a casual outfit."|
|![](imgs/results/semantic_02.png)|

|Style Queries|
|---|
|"a relaxed summer outfit for a casual outdoor setting."|
|![](imgs/results/style_01.png)|
|"a glamorous and sophisticated look suitable for a high-end fashion event or red-carpet appearance."|
|![](imgs/results/style_02.png)|

|Compositional Queries|
|---|
|"a combination of a white shirt, blue jeans, and a floral jacket."|
|![](imgs/results/compositional_01.png)|
|"a striking red dress paired with black accents and shoes."|
|![](imgs/results/compositional_02.png)|

# Project Structure

```
src/
├── config/
│   ├── config.yaml           # Pipeline configuration (models, coefficients, paths)
│   └── configs.py            # Config schema 
├── models/
│   ├── detector.py           # YOLO-based person crop detection
│   └── embedding_model.py    # OpenCLIP / Transformers embedder classes
├── utils/
│   ├── evaluate.py           # Hit@k / MRR evaluation across retrieval methods
│   └── metric_data.py        # Eval caption generation (VLM-based)
├── build_index.py            # Indexing entry point
├── search_engine.py          # Main search engine script
└── vector_db.py               # ChromaDB store (global + attribute collections) & retrieval logics
```

# Usage
To clone the repo & create the environment.<br>
````bash
git clone https://github.com/YuvrajBalagoni13/FashionRetrieval.git
cd FashionRetrieval
conda env create -f environment.yaml
````
The **most important part of the repo** is the [config.yaml](src/config/config.yaml), as it contains all the parameters needed for building indexer & using search engine.

## Config file
````bash
#Indexer properties
db_path: data/vector_DB/FashionDB                       # Path to save the chromadb             
data_path: data/test                                    # Path to the image dataset folder
data_size: 1000                                         # Dataset length to add in DB
global_embedding_model_name: hf-hub:Marqo/marqo-fashionSigLIP # Model for global embeds
global_embedder_type: open_clip                         # Model usage type (open_clip or transformers)
attribute_embedding_model_name: hf-hub:Marqo/marqo-fashionSigLIP # Model for attribute embeds
attribute_embedder_type: open_clip                      # Model usage type (open_clip or transformers)
detector_model_name: yolov8n.pt                         # Detection model for cropping
fix_image_ratio: false                                  # Fix extreme aspect ratio in cropped images
detector_conf_threshold: 0.5                            # Detection confidence threshold

# search engine properties
retrieval_type: fused                                   # Retrieval type (global, attribute, fused)
ranking_type: rrf                                       # Ranking type (rrf, fr)
global_coeff: 0.5                                       # Weightage to global embeds while ranking
attribute_coeff: 0.5                                    # Weightage to attribute embeds while ranking
````
If we want to change any property of the entire workflow this is the place to change it.<br>
Once we add all the properties here we can run our scripts for specific tasks.

## Build Indexer
Whenever we say **global embeddings** it means embeddings generated using the entire image & **attribute embeddings** mean embeddings generated from cropped images.<br>
````bash
python -m src.build_index
````
The above script will go through our dataset folder (data_path in [config.yaml](src/config/config.yaml)) & extract image's global & attribute embeddings & store all of it in a vectorDB (used ChromaDB for simplicity) at db_path as mentioned in [config.yaml](src/config/config.yaml).<br>

## Search Engine

````bash
python -m src.search_engine \
--query "query text" \
--top_k 5
````
This will take the query text, convert them into same embedding space as stored in vectorDB & retrieves samples based on the retrieval type & ranking type again mentioned in [config.yaml](src/config/config.yaml).<br>
There are total 3 ways to retrieve images - <br>
1. **global** — only using the global embeddings
2. **attribute** — only using the attribute embeddings
3. **fused** — using both global & attribute embeddings. The fused type has 2 ranking methods:
   1. **rrf (Reciprocal Rank Fusion)**:<br>
      $\text{RRF}(d) = \sum_{r \in R} \frac{C_r}{k + \text{rank}_r(d)}$
   2. **fr (Fusion Retrieval)**:<br>
      $\text{score}(d) = \sum_{r \in R} C_r \cdot (1 - \text{dist}_r(d))$<br>
The method that yielded the best results was fusion retrieval (fr).

## Evaluation
````bash
python -m src.utils.evaluate \
--output save_results.json # path to save result json
````
This will evaluate the system with all possible combinations of retrieval techniques against the eval data & return a result.json which will contain scores for all of them. <br>
(eval data was created using [metric_data.py](src/utils/metric_data.py) where we get descriptions for an image by taking evaluation into account, using VLMs)<br>
(PS: this eval set is not perfect as it is created to evaluate the instance level retrieval of samples which works for the attribute & compositional queries as they are more specific but fails for contextual / place & style queries as these offer a much wider possible space from the DB & are more categorical. Therefore will be avoiding them in the metrics comparison. <br>
A better approach for these queries would be to get a dataset with semantic retrieval labels to properly assess them instead of instance retrieval labels.) 

# Chosen Approach
A dual stream approach, where we get the global semantics and local attributes from the images by sending full image and cropped person image to the embedding model (Marqo/marqo-FashionSigLIP) which separates the fashion from the overall image & retrieve these samples using fusion retrieval where we do weighted sum of individual scores from global & attribute embeddings to get final ranking.<br>

### Indexer
![](imgs/indexer_02.png)
### Search Engine
![](imgs/search_engine_01.png)
## Different approaches explored
1. **Marqo-FashionSigLIP**<br>
   Using this model for both global & attribute embedidngs.
2. **Marqo-FashionCLIP**<br>
   Using this model for both global & attribute embedidngs.
3. **Marqo-FashionCLIP with fixed cropping ratio**<br>
   Making the crops aspect ratio fixed. Actually improved the result at attribute level for FashionCLIP
4. **Marqo-FashionSigLIP with fixed cropping ratio**<br>
   Not much improvement identical results without this.
5. **SigLIP (Global embeds) + FashionSigLIP (attribute embeds)**<br>
   Uses SigLIP for global embeddings & FashionSigLIP for attribute embeddings.<br>
   Gives better result than FashionCLIP & comparable results to FashionSigLIP but loads 2 models in memory which is not worth it considering it's performance.

# Comparision (Eval Metrics)

## For fused retrieval approach

Here global means we are retrieving samples with just normal image embeddings.<br>
fusion retrieval means with both normal & cropped image embeddings.<br>
<table>
  <tr>
    <th rowspan="2">Models</th>
    <th rowspan="2">Methods</th>
    <th colspan="4">Attribute queries</th>
    <th colspan="4">Semantic queries</th>
    <th colspan="4">Compositional queries</th>
  </tr>
  <tr>
    <th>Hit@1</th><th>Hit@5</th><th>Hit@10</th><th>MRR</th>
    <th>Hit@1</th><th>Hit@5</th><th>Hit@10</th><th>MRR</th>
    <th>Hit@1</th><th>Hit@5</th><th>Hit@10</th><th>MRR</th>
  </tr>
  <tr>
    <td rowspan="2"><strong>FashionSigLIP</strong></td>
   <td>global</td>
    <td>0.55</td><td>0.81</td><td>0.87</td><td>0.65</td>
    <td>0.30</td><td>0.48</td><td>0.57</td><td>0.39</td>
    <td>0.51</td><td>0.85</td><td>0.87</td><td>0.65</td>
   </tr>
   <tr>
   <td><strong>fusion retrieval</strong></td>
    <td><strong>0.63</strong></td><td><strong>0.84</strong></td><td><strong>0.90</strong></td><td><strong>0.71</strong></td>
    <td><strong>0.33</strong></td><td><strong>0.53</strong></td><td>0.60</td><td><strong>0.41</strong></td>
    <td><strong>0.63</strong></td><td><strong>0.86</strong></td><td><strong>0.88</strong></td><td><strong>0.72</strong></td>
  </tr>
  <tr>
    <td rowspan="2">FashionCLIP</td>
   <td>global</td>
    <td>0.57</td><td>0.77</td><td>0.83</td><td>0.65</td>
    <td>0.26</td><td>0.44</td><td>0.47</td><td>0.34</td>
    <td>0.45</td><td>0.71</td><td>0.81</td><td>0.59</td>
  </tr>
  <tr>
   <td>fusion retrieval</td>
    <td>0.57</td><td>0.73</td><td>0.82</td><td>0.65</td>
    <td>0.31</td><td>0.39</td><td>0.47</td><td>0.35</td>
    <td>0.37</td><td>0.76</td><td>0.78</td><td>0.55</td>
  </tr>
  <tr>
    <td rowspan="2">FashionCLIP-fixed crop ratio</td>
   <td>global</td>
    <td>0.59</td><td>0.76</td><td>0.84</td><td>0.67</td>
    <td>0.27</td><td>0.41</td><td>0.47</td><td>0.33</td>
    <td>0.43</td><td>0.67</td><td>0.82</td><td>0.56</td>
  </tr>
  <tr>
   <td>fusion retrieval</td>
    <td>0.59</td><td>0.76</td><td>0.84</td><td>0.67</td>
    <td>0.27</td><td>0.41</td><td>0.47</td><td>0.33</td>
    <td>0.43</td><td>0.67</td><td>0.82</td><td>0.56</td>
  </tr>
  <tr>
    <td rowspan="2">SigLip + FashionSigLIP</td>
    <td>global</td>
    <td>0.43</td><td>0.67</td><td>0.77</td><td>0.53</td>
    <td>0.22</td><td>0.38</td><td><strong>0.63</strong></td><td>0.31</td>
    <td>0.43</td><td>0.71</td><td>0.73</td><td>0.54</td>
  </tr>
    <td>fusion retrieval</td>
    <td>0.55</td><td>0.82</td><td>0.88</td><td>0.66</td>
    <td>0.31</td><td>0.51</td><td>0.61</td><td>0.39</td>
    <td>0.55</td><td>0.79</td><td>0.83</td><td>0.65</td>
  </tr>
</table>

We can see that, fusionSigLIP performs the best amongst all of them & in it the fusion retrieval works much better than the global one.
### Why?
1. Well fashionSigLIP model is a superior model compared to fashionCLIP & SigLIP for this task.
2. **fusion retrieval performs even better then just using fashionSigLIP**, because here when we get normal & cropped image embeddings, the cropped image contains better representation of the fashion details like here.
   <table>
   <tr>
    <th rowspan="2">Models</th>
    <th rowspan="2">Methods</th>
    <th colspan="4">Attribute queries</th>
    <th colspan="4">Semantic queries</th>
    <th colspan="4">Compositional queries</th>
  </tr>
  <tr>
    <th>Hit@1</th><th>Hit@5</th><th>Hit@10</th><th>MRR</th>
    <th>Hit@1</th><th>Hit@5</th><th>Hit@10</th><th>MRR</th>
    <th>Hit@1</th><th>Hit@5</th><th>Hit@10</th><th>MRR</th>
  </tr>
  <tr>
    <td rowspan="2"><strong>FashionSigLIP</strong></td>
   <td>global</td>
    <td>0.55</td><td>0.81</td><td>0.87</td><td>0.65</td>
    <td>0.30</td><td>0.48</td><td>0.57</td><td>0.39</td>
    <td>0.51</td><td>0.85</td><td>0.87</td><td>0.65</td>
   </tr>
   <tr>
   <td><strong>attribute</strong></td>
    <td><strong>0.65</strong></td><td><strong>0.85</strong></td><td><strong>0.92</strong></td><td><strong>0.73</strong></td>
    <td><strong>0.33</strong></td><td><strong>0.48</strong></td><td><strong>0.57</strong></td><td><strong>0.39</strong></td>
    <td><strong>0.61</strong></td><td><strong>0.88</strong></td><td><strong>0.88</strong></td><td><strong>0.73</strong></td>
   </tr>
   </table>
These are scores which we got from raw attribute embeddings.<br>
But we can't entirely rely on them as they don't perform well on contextual/place based queries (which is one of the eval criteria), which is obvious as the cropped images don't have signals for these queries.
So therefore using a fused approach with fashionSigLIP is better.

### FashionCLIP - with fixed crop ratio -
#### Why did I tried this?
Well, the naive FashionCLIP was given poor results from just attribute embeddings as compared to just global embeddings on all queries which felt a bit counter intuitive.<br>
So the reason for this low performance was that when we were cropping the image the cropped image had a larger ratio (height / width), which causes the image to loss signals across the image due to too squishing while resizing.<br>
For this reason I tried to keep the ratio of the cropped images fixed which definitely improved the result.<br>
<table>
   <tr>
    <th rowspan="2">Models</th>
    <th rowspan="2">Methods</th>
    <th colspan="4">Attribute queries</th>
    <th colspan="4">Semantic queries</th>
    <th colspan="4">Compositional queries</th>
  </tr>
  <tr>
    <th>Hit@1</th><th>Hit@5</th><th>Hit@10</th><th>MRR</th>
    <th>Hit@1</th><th>Hit@5</th><th>Hit@10</th><th>MRR</th>
    <th>Hit@1</th><th>Hit@5</th><th>Hit@10</th><th>MRR</th>
  </tr>
  <tr>
    <td><strong>FashionCLIP</strong></td>
   <td>attribute</td>
    <td>0.31</td><td>0.63</td><td>0.69</td><td>0.44</td>
    <td>0.10</td><td>0.27</td><td>0.31</td><td>0.17</td>
    <td>0.24</td><td>0.51</td><td>0.57</td><td>0.33</td>
   </tr>
   <tr>
   <td><strong>FashionCLIP-fixed crop ratio</strong></td>
   <td><strong>attribute</strong></td>
    <td><strong>0.51</strong></td><td><strong>0.73</strong></td><td><strong>0.78</strong></td><td><strong>0.62</strong></td>
    <td><strong>0.14</strong></td><td><strong>0.35</strong></td><td><strong>0.41</strong></td><td><strong>0.22</strong></td>
    <td><strong>0.33</strong></td><td><strong>0.71</strong></td><td><strong>0.82</strong></td><td><strong>0.46</strong></td>
   </tr>
   </table>

I also tried this with FashionSigLIP too, just to see if there will be any improvement but there was no change in the result.<br>
So conclusion is that, SigLIP models are aspect ratio invariant where as CLIP losses it performance as the ration increases.

# Future Aspects / Work
There are a lot of things that we can further do or test to improve the approach & performance & also make it more robust to variety of queries.
1. Get the data annotated for contextual/Place & style queries for semantic retrieval. Currently the eval data only consists of instance retrieval which i think is not the best way to assess this type of queries as they are more categorical.
2. We can extend the approach further by getting key words which describe the style, place, environment, weather & fashion in general for the dataset & store them in the vector database along with the embeddings, & when we send a query we fetch/retrieve N number of samples from the DB & re-rank them based on the key word matching of these descriptions.<br>
   I wanted to try this, & for generating key descriptions we either send API calls to VLMs or we can run them locally, both of which were kind of limiting given the time frame & resources so I left this method for later future work.<br>
   This method can also be a bottleneck for scalability of the system as we scale it to like 1M samples in the database so we would need to send 1M API calls to model which is not a viable option, so locally running VLMs would be better option given we have decent resources to run them.

## Initial Approach
![](imgs/indexer_01.png)

![](imgs/search_engine_02.png)

This was the initial idea, but due to time & resource constraint I reached till the current approach.