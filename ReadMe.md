# TopAI: AI-powered Optimal Structural Topology Generation Application


**TopAI** web application generates optimal structural topology. The structure is a square cantilever beam with one end fixed. This interactive app lets user specify load acting on the cantilever beam. In addition, the user can specify the number of designs and the random seed. Based on user requirement, the application can generate multiples design options for a given load conditions (although some might look similar).

<p align="center">
  <img src="./assets/webapp_image.png" alt="User interface for TopAI application" width="220">
</p>

## TopAI - Application Architecture

### Request and Inference

```mermaid
flowchart LR
    A["Streamlit<br/>User Inputs"] --> B["HTTP POST<br/>JSON Request"]
    B --> C["FastAPI<br/>Validation"]
    C --> D["Preprocessing<br/>Condition Vector"]
    D --> E["PyTorch CVAE<br/>Inference"]
```

### Response and Visualization

```mermaid
flowchart LR
    F["Density Arrays<br/>60 × 60"] --> G["Postprocessing<br/>PNG Images"]
    G --> H["HTTP 200 OK<br/>JSON Response"]
    H --> I["Streamlit<br/>Display Topology Designs"]
```

Architecturally, **TopAI** has two components: backend and frontend. Frontend provides the web interface and lets user interactively select the load location, force direction, number of samples, and seed. Then it POSTs an API request to backend with the user requirements as payload.  

Backend receives the request and validates the load position, angle, and sample count. It does the preprocessing such as normalizing coordinates and calculating the force components. 

The CVAE inference pipeline receives the preprocessed condition vector and the random latent samples and generates the density arrays. For instance, if user requested 3 samples, it generates 3 density arrays. 

Before sending the response to frontend, the backend further postprocesses the density arrays. It converts density arrays into PNG images. The response now comprises of the density arrays, and encoded PNG images.

Frontend receives the response from the backend and displays the various topology designs for a given load condition.