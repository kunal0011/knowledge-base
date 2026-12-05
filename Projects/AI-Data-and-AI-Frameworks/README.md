# Data & AI Computing Frameworks Master Knowledge Base

[![NumPy](https://img.shields.io/badge/NumPy-2.x%20Vectorized%20Computing-blue.svg)](#domain-i-numpy-numerical-computing--strided-buffers)
[![Pandas](https://img.shields.io/badge/Pandas-2.x%20Tabular%20Analytics-darkgreen.svg)](#domain-ii-pandas-tabular-data--arrow-memory)
[![PySpark](https://img.shields.io/badge/Apache%20Spark-3.5%2B%20Distributed%20Engine-orange.svg)](#domain-iii-apache-spark-pyspark-distributed-cluster-computing)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20Deep%20Learning-red.svg)](#domain-iv-pytorch-deep-learning--tensor-compilation)
[![Databricks](https://img.shields.io/badge/Databricks-Lakehouse%20%26%20Mosaic%20AI-crimson.svg)](#domain-v-databricks-unified-lakehouse-governance--generative-ai)
[![Snowflake](https://img.shields.io/badge/Snowflake-Multi--Cluster%20Lakehouse-29B5E8.svg)](#domain-vi-snowflake-multi-cluster-shared-data-lakehouse-governance--cortex-ai)
[![Target Level](https://img.shields.io/badge/Engineering%20Level-Staff%20%7C%20Principal%20ML%2FData%20Architect-purple.svg)](#the-6-part-technical-standard)

> A production-grade, authoritative reference manual and systems textbook covering the six foundational computing frameworks of modern Machine Learning, Data Engineering, and Artificial Intelligence: **NumPy**, **Pandas**, **Apache Spark (PySpark)**, **PyTorch**, **Databricks**, and **Snowflake**. 
> 
> Grounded in canonical literature (*Oliphant, McKinney, Chambers, Zaharia, Stevens, Antiga, Ghodsi, Dageville, Cruanes, Zukowski, Avila*), low-level memory architectures, compiled execution engines, and production pitfalls.

---

## 🏛️ Architectural Comparison Matrix

| Architectural Dimension | NumPy (`np.ndarray`) | Pandas (`DataFrame`) | Apache Spark (`DataFrame` / `Dataset`) | PyTorch (`torch.Tensor`) | Databricks Lakehouse Platform | Snowflake Data Cloud |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary Domain** | Strided N-D Numerical Computing | Tabular Wrangling & Relational Algebra | Large-Scale Distributed Big Data Processing | Deep Learning, Autograd & Neural Networks | Unified Lakehouse, Enterprise ETL, BI & Generative AI | Multi-Cluster Shared Data Lakehouse, SQL Warehousing & Cortex AI |
| **Foundational Literature** | *Guide to NumPy* (Travis Oliphant) | *Python for Data Analysis* (Wes McKinney) | *Spark: The Definitive Guide* (Chambers & Zaharia) | *Deep Learning with PyTorch* (Stevens et al.) | *The Databricks Lakehouse Platform* (Zaharia & Ghodsi) | *The Snowflake Elastic Data Warehouse* (Dageville et al.) |
| **Underlying Memory Model** | Contiguous C/Fortran buffer, strides, shape | `BlockManager` (NumPy 2D blocks) / PyArrow | Tungsten off-heap row/column binary memory | 1D contiguous `Storage` pointer + strides | Native C++ SIMD Vectors (Photon) & Off-Heap Spark | Ephemeral NVMe SSD Cache, Worker RAM & S3/Blob Micro-Partitions |
| **Execution Paradigm** | Vectorized C loops via ufuncs | Vectorized C / Cython / PyArrow kernels | Lazy DAG evaluation, Whole-Stage CodeGen | Dynamic Tape Autograd DAG, eager or compiled | Photon C++ Vectorized Core & Serverless Spark | Vectorized SIMD C++ Push-Pipeline across Stateless Warehouses |
| **Hardware Targets** | Single-node CPU (MKL, OpenBLAS) | Single-node CPU (Arrow, SIMD) | Distributed cluster (JVM executors, off-heap) | Heterogeneous: CPU, NVIDIA CUDA, Apple MPS | Multi-Cloud Serverless CPU & GPU (AWS, Azure, GCP) | Multi-Cloud Stateless Virtual Warehouses (AWS, Azure, GCP) |
| **Compiler & Optimization** | Numba / Cython JIT | `pd.eval()`, PyArrow SIMD | Catalyst Query Optimizer & Tungsten Engine | TorchDynamo, AOTAutograd, TorchInductor | Photon Engine, Liquid Clustering, Predictive I/O | Cloud Services CBO, FoundationDB Metadata Micro-Partition Pruning |
| **Scale Envelope** | In-Memory (RAM-bound), memmap for disk | In-Memory (RAM-bound, ~1/5x available RAM) | Out-of-Core, Petabyte scale across clusters | GPU VRAM-bound, multi-node scaling via DDP/FSDP | Exabyte Cloud Scale with Instant Serverless Elasticity | Multi-Petabyte Elastic Decoupled Storage & Multi-Cluster Scale |

---

## 🔬 The 6-Part Technical Standard

Every chapter across this knowledge base adheres to a strict 6-point publication standard:

1. **Canonical Motivation & Theoretical Foundation**: The mathematical and architectural rationale directly citing framework creators.
2. **Underlying Runtime, Memory & Execution Architecture**: Hardware-level ASCII memory layouts, byte strides, buffer protocols, JVM memory pools, or CUDA kernel streams.
3. **Core API Mechanics & Modern Idiomatic Patterns**: High-throughput idioms targeting modern versions (NumPy 2.x, Pandas 2.x, Spark 3.5+, PyTorch 2.x).
4. **Practical Systems & Production Use Cases**: Real-world high-throughput pipelines, streaming engines, and distributed setups.
5. **Annotated Code Implementations & Execution Traces**: Complete, runnable scripts with performance benchmarks and memory profiling.
6. **Authoritative Gotchas, Pitfalls & Performance Anti-Patterns**: Silent casting, hidden memory copies vs views, `SettingWithCopyWarning`, partition skews, and autograd memory leaks.

---

## 📚 Curriculum & Chapter Directory

```
Projects/AI-Data-and-AI-Frameworks/
├── README.md                                         # This Master Portal
├── NumPy/                                            # Domain I: Numerical & Strided Computing
├── Pandas/                                           # Domain II: Tabular Analytics & Relational Algebra
├── PySpark/                                          # Domain III: Distributed Big Data & Cluster Computing
├── PyTorch/                                          # Domain IV: Deep Learning, Autograd & Compilation
├── Databricks/                                       # Domain V: Unified Lakehouse, MLOps & GenAI
└── Snowflake/                                        # Domain VI: Multi-Cluster Shared Data Lakehouse & Cortex AI
```

---

### Domain I: NumPy (Numerical Computing & Strided Buffers)
*Canonical References: Travis Oliphant (*Guide to NumPy*), Wes McKinney (*Python for Data Analysis*)*

* **Overview & Quick Reference:** [`NumPy/README.md`](NumPy/README.md)
* **Chapter 01:** [`01. ndarray Architecture, Strides & Memory Layout.md`](NumPy/01.%20ndarray%20Architecture%2C%20Strides%20%26%20Memory%20Layout.md) — C-contiguous vs Fortran layouts, `PyArrayObject`, pointer arithmetic, strides.
* **Chapter 02:** [`02. Data Types, Casting & Memory Footprint.md`](NumPy/02.%20Data%20Types%2C%20Casting%20%26%20Memory%20Footprint.md) — Dtypes, safe casting rules, byte swapping, memory alignment, precision tradeoffs.
* **Chapter 03:** [`03. Indexing, Slicing, Views vs Copies & Masking.md`](NumPy/03.%20Indexing%2C%20Slicing%2C%20Views%20vs%20Copies%20%26%20Masking.md) — Basic slicing (zero-copy views) vs Advanced integer/boolean indexing (memory copies).
* **Chapter 04:** [`04. Vectorization, Ufuncs & Mathematical Computations.md`](NumPy/04.%20Vectorization%2C%20Ufuncs%20%26%20Mathematical%20Computations.md) — Universal functions, `reduce`, `accumulate`, `outer`, `at`, SIMD execution.
* **Chapter 05:** [`05. Broadcasting Mechanics & Multidimensional Alignment.md`](NumPy/05.%20Broadcasting%20Mechanics%20%26%20Multidimensional%20Alignment.md) — The formal 2-rule broadcasting algorithm, virtual dimension expansion without data copying.
* **Chapter 06:** [`06. Linear Algebra, Matrix Decompositions & BLAS-LAPACK.md`](NumPy/06.%20Linear%20Algebra%2C%20Matrix%20Decompositions%20%26%20BLAS-LAPACK.md) — `numpy.linalg`, MKL/OpenBLAS backends, Cholesky, QR, SVD, and Eigenvalue systems.
* **Chapter 07:** [`07. Array Manipulation, Reshaping & Structural Transformations.md`](NumPy/07.%20Array%20Manipulation%2C%20Reshaping%20%26%20Structural%20Transformations.md) — Reshaping rules, transposition without copies, concatenation, stacking, and splitting.
* **Chapter 08:** [`08. Structured Arrays, Record Arrays & Binary Data.md`](NumPy/08.%20Structured%20Arrays%2C%20Record%20Arrays%20%26%20Binary%20Data.md) — Heterogeneous schemas, memory offsets, byte padding, and binary protocol serialization.
* **Chapter 09:** [`09. Memory-Mapped Files (memmap) & Out-of-Core Processing.md`](NumPy/09.%20Memory-Mapped%20Files%20%28memmap%29%20%26%20Out-of-Core%20Processing.md) — Virtual memory mapping, OS page cache, processing datasets larger than RAM.
* **Chapter 10:** [`10. Random Number Generation, BitGenerators & Numerical Stability.md`](NumPy/10.%20Random%20Number%20Generation%2C%20BitGenerators%20%26%20Numerical%20Stability.md) — `np.random.Generator`, PCG64, SeedSequences, IEEE 754 floating-point underflow/cancellation.

---

### Domain II: Pandas (Tabular Data & Arrow Memory)
*Canonical References: Wes McKinney (*Python for Data Analysis, 3rd Ed.*), Matt Harrison (*Effective Pandas*)*

* **Overview & Quick Reference:** [`Pandas/README.md`](Pandas/README.md)
* **Chapter 01:** [`01. Series & DataFrame Internals, BlockManager & Arrow Backend.md`](Pandas/01.%20Series%20%26%20DataFrame%20Internals%2C%20BlockManager%20%26%20Arrow%20Backend.md) — Hash-based Index, columnar `BlockManager`, and Apache Arrow integration.
* **Chapter 02:** [`02. Data Ingestion, Serialization & High-Performance IO.md`](Pandas/02.%20Data%20Ingestion%2C%20Serialization%20%26%20High-Performance%20IO.md) — Parquet, Feather, CSV chunking, PyArrow parser engines, schema typing.
* **Chapter 03:** [`03. Indexing, Selection, MultiIndex & SettingWithCopyWarning.md`](Pandas/03.%20Indexing%2C%20Selection%2C%20MultiIndex%20%26%20SettingWithCopyWarning.md) — `.loc` vs `.iloc`, hierarchical MultiIndex, cross-sections, and fixing chained indexing traps.
* **Chapter 04:** [`04. Missing Data Mechanics, Nullable Types & Imputation.md`](Pandas/04.%20Missing%20Data%20Mechanics%2C%20Nullable%20Types%20%26%20Imputation.md) — `NaN` vs `None` vs `pd.NA`, nullable integer/boolean dtypes, and three-valued logic.
* **Chapter 05:** [`05. Transformations, Vectorization & Method Chaining.md`](Pandas/05.%20Transformations%2C%20Vectorization%20%26%20Method%20Chaining.md) — Method chaining pipelines, `.apply()` pitfalls, `pd.eval()` and `DataFrame.query()`.
* **Chapter 06:** [`06. GroupBy & Split-Apply-Combine Mechanics.md`](Pandas/06.%20GroupBy%20%26%20Split-Apply-Combine%20Mechanics.md) — Hash grouping mechanics, multi-aggregations (`.agg()`), transforms (`.transform()`), and filters.
* **Chapter 07:** [`07. Reshaping, Pivoting, Melting & Crosstabs.md`](Pandas/07.%20Reshaping%2C%20Pivoting%2C%20Melting%20%26%20Crosstabs.md) — `pivot`, `pivot_table`, wide-to-long normalization (`melt`), `stack`/`unstack`, and `crosstab`.
* **Chapter 08:** [`08. Relational Algebra, Merges, Joins & Concatenation.md`](Pandas/08.%20Relational%20Algebra%2C%20Merges%2C%20Joins%20%26%20Concatenation.md) — Relational joins, hash vs sort-merge join mechanics, join validation, and indicator columns.
* **Chapter 09:** [`09. Time Series Analysis, Resampling & Rolling Windows.md`](Pandas/09.%20Time%20Series%20Analysis%2C%20Resampling%20%26%20Rolling%20Windows.md) — `DatetimeIndex`, frequency offsets, time zone localization, resampling, and rolling/exponential stats.
* **Chapter 10:** [`10. Categorical Data, Memory Optimization & PyArrow Dtypes.md`](Pandas/10.%20Categorical%20Data%2C%20Memory%20Optimization%20%26%20PyArrow%20Dtypes.md) — `CategoricalDtype` integer dictionary encoding, memory reduction, and Arrow backend conversion.

---

### Domain III: Apache Spark / PySpark (Distributed Cluster Computing)
*Canonical References: Bill Chambers & Matei Zaharia (*Spark: The Definitive Guide*), Jules Damji (*Learning Spark*)*

* **Overview & Quick Reference:** [`PySpark/README.md`](PySpark/README.md)
* **Chapter 01:** [`01. Spark Architecture, Cluster Execution & Catalyst-Tungsten.md`](PySpark/01.%20Spark%20Architecture%2C%20Cluster%20Execution%20%26%20Catalyst-Tungsten.md) — Driver, Executors, Tasks, Catalyst Query Optimizer, and Tungsten Whole-Stage CodeGen.
* **Chapter 02:** [`02. RDD Fundamentals, DAG Lineage & Fault Tolerance.md`](PySpark/02.%20RDD%20Fundamentals%2C%20DAG%20Lineage%20%26%20Fault%20Tolerance.md) — Resilient Distributed Datasets, narrow vs wide dependencies, lazy DAG evaluation, fault recomputation.
* **Chapter 03:** [`03. DataFrames, Datasets & Spark SQL Engine.md`](PySpark/03.%20DataFrames%2C%20Datasets%20%26%20Spark%20SQL%20Engine.md) — Catalyst query execution stages (Parsed, Analyzed, Optimized, Physical, CodeGen), Column expressions.
* **Chapter 04:** [`04. Partitioning, Shuffling & Data Skew Optimization.md`](PySpark/04.%20Partitioning%2C%20Shuffling%20%26%20Data%20Skew%20Optimization.md) — Hash vs Range partitioning, shuffle mechanics, Adaptive Query Execution (AQE), and key salting.
* **Chapter 05:** [`05. Distributed Join Strategies & Performance Tuning.md`](PySpark/05.%20Distributed%20Join%20Strategies%20%26%20Performance%20Tuning.md) — Broadcast Hash Join (BHJ), Shuffle Hash Join (SHJ), Sort-Merge Join (SMJ), broadcast thresholds.
* **Chapter 06:** [`06. User-Defined Functions (UDFs) & Vectorized Pandas UDFs.md`](PySpark/06.%20User-Defined%20Functions%20%28UDFs%29%20%26%20Vectorized%20Pandas%20UDFs.md) — Py4J serialization costs, standard Python UDF bottlenecks, and Arrow-powered Vectorized Pandas UDFs.
* **Chapter 07:** [`07. Memory Management, Storage Levels & Caching.md`](PySpark/07.%20Memory%20Management%2C%20Storage%20Levels%20%26%20Caching.md) — Unified memory model (Execution vs Storage), On-Heap vs Off-Heap memory, persistence levels, GC tuning.
* **Chapter 08:** [`08. Distributed File Formats, Parquet, ORC & Delta Lake.md`](PySpark/08.%20Distributed%20File%20Formats%2C%20Parquet%2C%20ORC%20%26%20Delta%20Lake.md) — Columnar storage, predicate pushdown, partition pruning, and Delta Lake ACID transaction logs.
* **Chapter 09:** [`09. Structured Streaming, Watermarks & Stateful Processing.md`](PySpark/09.%20Structured%20Streaming%2C%20Watermarks%20%26%20Stateful%20Processing.md) — Micro-batch engine, event-time processing, watermarking, state stores, and exactly-once delivery.
* **Chapter 10:** [`10. Spark Operations, Monitoring, UI Profiling & Troubleshooting.md`](PySpark/10.%20Spark%20Operations%2C%20Monitoring%2C%20UI%20Profiling%20%26%20Troubleshooting.md) — Spark UI analysis, diagnosing Executor OOM, FetchFailedException, skewed stages, and GC pressure.

---

### Domain IV: PyTorch (Deep Learning & Tensor Compilation)
*Canonical References: Eli Stevens et al. (*Deep Learning with PyTorch*), Adam Paszke et al. (PyTorch Core Architecture)*

* **Overview & Quick Reference:** [`PyTorch/README.md`](PyTorch/README.md)
* **Chapter 01:** [`01. Tensor Architecture, Storage, Strides & Memory Layout.md`](PyTorch/01.%20Tensor%20Architecture%2C%20Storage%2C%20Strides%20%26%20Memory%20Layout.md) — Tensor metadata vs 1D contiguous `Storage`, strides, views vs copies, memory pinning, CUDA streams.
* **Chapter 02:** [`02. Autograd Mechanics, Computation Graph & Custom Functions.md`](PyTorch/02.%20Autograd%20Mechanics%2C%20Computation%20Graph%20%26%20Custom%20Functions.md) — Dynamic DAG of `Node` and `Edge` objects, `grad_fn`, backward passes, leaf tensors, custom autograd functions.
* **Chapter 03:** [`03. Neural Network Modules, Parameters, Buffers & Hooks.md`](PyTorch/03.%20Neural%20Network%20Modules%2C%20Parameters%2C%20Buffers%20%26%20Hooks.md) — `nn.Module` lifecycle, `Parameter` vs non-trainable `Buffer`, forward/backward hooks, weight initialization.
* **Chapter 04:** [`04. Optimization Algorithms, Loss Functions & LR Schedulers.md`](PyTorch/04.%20Optimization%20Algorithms%2C%20Loss%20Functions%20%26%20LR%20Schedulers.md) — First-principles mechanics of SGD, Momentum, Adam, AdamW, loss formulations, LR schedulers, gradient clipping.
* **Chapter 05:** [`05. Data Pipelines, Datasets, DataLoaders & Multiprocessing.md`](PyTorch/05.%20Data%20Pipelines%2C%20Datasets%2C%20DataLoaders%20%26%20Multiprocessing.md) — `Dataset` vs `IterableDataset`, `DataLoader` multiprocessing IPC, shared memory, custom `collate_fn`.
* **Chapter 06:** [`06. Training Workflows, State Management & Checkpointing.md`](PyTorch/06.%20Training%20Workflows%2C%20State%20Management%20%26%20Checkpointing.md) — Production training loop patterns, train vs eval mode mechanics, checkpointing state dictionaries, early stopping.
* **Chapter 07:** [`07. Mixed Precision Training (AMP) & Hardware Acceleration.md`](PyTorch/07.%20Mixed%20Precision%20Training%20%28AMP%29%20%26%20Hardware%20Acceleration.md) — IEEE FP32 vs FP16 vs BF16, `torch.amp.autocast`, `GradScaler`, preventing underflow, CUDA streams.
* **Chapter 08:** [`08. Distributed Deep Learning (DDP, FSDP & Parallelism).md`](PyTorch/08.%20Distributed%20Deep%20Learning%20%28DDP%2C%20FSDP%20%26%20Parallelism%29.md) — `DistributedDataParallel`, NCCL Ring-AllReduce, Fully Sharded Data Parallel (FSDP), gradient synchronization.
* **Chapter 09:** [`09. PyTorch Compilation (TorchDynamo, AOTAutograd & Inductor).md`](PyTorch/09.%20PyTorch%20Compilation%20%28TorchDynamo%2C%20AOTAutograd%20%26%20Inductor%29.md) — `torch.compile` internals: TorchDynamo bytecode capture, AOTAutograd graph tracing, TorchInductor Triton codegen.
* **Chapter 10:** [`10. Model Deployment, Serialization, ONNX & Quantization.md`](PyTorch/10.%20Model%20Deployment%2C%20Serialization%2C%20ONNX%20%26%20Quantization.md) — Clean serialization, TorchScript JIT, ONNX export, dynamic/static quantization, and QAT.

---

### Domain V: Databricks (Unified Lakehouse Governance & Generative AI)
*Canonical References: Matei Zaharia & Ali Ghodsi (*The Databricks Lakehouse Platform*), Denny Lee et al. (*Delta Lake: The Definitive Guide*)*

* **Overview & Quick Reference:** [`Databricks/README.md`](Databricks/README.md)
* **Chapter 01:** [`01. Databricks Architecture, Control Plane & Data Plane.md`](Databricks/01.%20Databricks%20Architecture%2C%20Control%20Plane%20%26%20Data%20Plane.md) — Control Plane vs Customer Data Plane, Secure Cluster Connectivity (No Public IPs), Serverless pools, Photon C++ vectorized core.
* **Chapter 02:** [`02. Unity Catalog & Unified Lakehouse Governance.md`](Databricks/02.%20Unity%20Catalog%20%26%20Unified%20Lakehouse%20Governance.md) — 3-Level Namespace (`catalog.schema.table/volume/model`), Managed vs External Tables, Volumes, Row Filters & Column Masks, Delta Sharing.
* **Chapter 03:** [`03. Delta Lake on Databricks & Storage Engine Mechanics.md`](Databricks/03.%20Delta%20Lake%20on%20Databricks%20%26%20Storage%20Engine%20Mechanics.md) — Liquid Clustering (Hilbert curves replacing Z-Order), Deletion Vectors (Roaring Bitmaps), UniForm (Iceberg sync), CDF.
* **Chapter 04:** [`04. Delta Live Tables (DLT) & Declarative Pipeline Orchestration.md`](Databricks/04.%20Delta%20Live%20Tables%20%28DLT%29%20%26%20Declarative%20Pipeline%20Orchestration.md) — Declarative ETL (`@dlt.table`), Streaming Tables vs Materialized Views, Auto Loader (`cloudFiles`), Expectations data quality circuit breakers.
* **Chapter 05:** [`05. Databricks Workflows, Task Orchestration & Serverless Jobs.md`](Databricks/05.%20Databricks%20Workflows%2C%20Task%20Orchestration%20%26%20Serverless%20Jobs.md) — Multi-task DAG workflows, Serverless Jobs execution, `taskValues` state sharing, Conditional task routing (If/Else, For-Each), Smart Repair.
* **Chapter 06:** [`06. Databricks SQL & Serverless Photon Warehousing.md`](Databricks/06.%20Databricks%20SQL%20%26%20Serverless%20Photon%20Warehousing.md) — Serverless SQL Warehouses, Photon SIMD memory layout, Query Profile waterfall diagnostics, Disk Cache vs Result Cache, Materialized Views in DBSQL.
* **Chapter 07:** [`07. MLflow & End-to-End Machine Learning Operations (MLOps).md`](Databricks/07.%20MLflow%20%26%20End-to-End%20Machine%20Learning%20Operations%20%28MLOps%29.md) — MLflow Tracking, Autologging, Model Registry in Unity Catalog, Feature Engineering in UC, Canary deployments, and model governance.
* **Chapter 08:** [`08. Generative AI, Mosaic AI & Model Serving.md`](Databricks/08.%20Generative%20AI%2C%20Mosaic%20AI%20%26%20Model%20Serving.md) — Mosaic AI Model Serving, Vector Search with Delta sync, Lakehouse RAG architectures, AI SQL Functions (`ai_query()`, `ai_summarize()`, `ai_classify()`).
* **Chapter 09:** [`09. Lakehouse Security, Networking & Identity Federation.md`](Databricks/09.%20Lakehouse%20Security%2C%20Networking%20%26%20Identity%20Federation.md) — Secure Cluster Connectivity (No Public IPs), Storage Credentials & External Locations, SCIM provisioning, System Tables (`system.access.audit`, `system.billing.usage`).
* **Chapter 10:** [`10. Enterprise Production Blueprint & CICD with Databricks Asset Bundles (DABs).md`](Databricks/10.%20Enterprise%20Production%20Blueprint%20%26%20CICD%20with%20Databricks%20Asset%20Bundles%20%28DABs%29.md) — Databricks Asset Bundles (`databricks.yml`), Multi-environment CI/CD (Dev/Staging/Prod), Auto Loader $\rightarrow$ DLT $\rightarrow$ MLflow $\rightarrow$ Serverless Job.

---

### Domain VI: Snowflake (Multi-Cluster Shared Data Lakehouse, Governance & Cortex AI)
*Canonical References: Benoit Dageville, Thierry Cruanes, Marcin Zukowski (*The Snowflake Elastic Data Warehouse*, SIGMOD 2016), Joyce Kay Avila (*Snowflake: The Definitive Guide*)*

* **Overview & Quick Reference:** [`Snowflake/README.md`](Snowflake/README.md)
* **Chapter 01:** [`01. Snowflake Multi-Cluster Shared Data Architecture.md`](Snowflake/01.%20Snowflake%20Multi-Cluster%20Shared%20Data%20Architecture.md) — Three-tier decoupled architecture (Cloud Services, Virtual Warehouses, Central Storage), Editions, Multi-Cluster warehouse autoscaling, Terraform IaC.
* **Chapter 02:** [`02. Storage Internals, Micro-Partitions & Clustering.md`](Snowflake/02.%20Storage%20Internals%2C%20Micro-Partitions%20%26%20Clustering.md) — Immutable FDN columnar format, metadata pruning, clustering depth/ratio, `CLUSTER BY`, and Automatic Clustering.
* **Chapter 03:** [`03. Virtual Warehouses, Compute Sizing & Concurrency.md`](Snowflake/03.%20Virtual%20Warehouses%2C%20Compute%20Sizing%20%26%20Concurrency.md) — T-shirt sizing (XS-6XL), per-second billing, local NVMe SSD vs remote S3 spilling, Query Profile waterfall diagnostics, FinOps.
* **Chapter 04:** [`04. Data Ingestion Topologies - Copy Into, Snowpipe & Snowpipe Streaming.md`](Snowflake/04.%20Data%20Ingestion%20Topologies%20-%20Copy%20Into%2C%20Snowpipe%20%26%20Snowpipe%20Streaming.md) — Batch `COPY INTO`, event-driven Snowpipe, sub-second Snowpipe Streaming API, `VARIANT` and `FLATTEN`.
* **Chapter 05:** [`05. Continuous Data Pipelines - Streams, Tasks & Dynamic Tables.md`](Snowflake/05.%20Continuous%20Data%20Pipelines%20-%20Streams%2C%20Tasks%20%26%20Dynamic%20Tables.md) — Table Streams (CDC), Task DAG orchestration with `AFTER`, and declarative continuous Dynamic Tables (`TARGET_LAG`).
* **Chapter 06:** [`06. Data Governance, Security & Access Control (RBAC, Masking, RLS).md`](Snowflake/06.%20Data%20Governance%2C%20Security%20%26%20Access%20Control%20%28RBAC%2C%20Masking%2C%20RLS%29.md) — RBAC hierarchy (Functional vs Access Roles), Dynamic Data Masking, Row Access Policies, Object Tagging ABAC, Tri-Secret Secure.
* **Chapter 07:** [`07. Time Travel, Fail-Safe, Zero-Copy Cloning & Data Sharing.md`](Snowflake/07.%20Time%20Travel%2C%20Fail-Safe%2C%20Zero-Copy%20Cloning%20%26%20Data%20Sharing.md) — Continuous Data Protection (0-90 days), `UNDROP`, Fail-Safe, instantaneous Zero-Copy Cloning, Secure Data Sharing, Secure Views.
* **Chapter 08:** [`08. Open Lakehouse Integration - Snowflake Apache Iceberg Tables.md`](Snowflake/08.%20Open%20Lakehouse%20Integration%20-%20Snowflake%20Apache%20Iceberg%20Tables.md) — External Volumes (S3/ADLS/GCS), Snowflake-managed vs External Catalog (Glue/Polaris), open Parquet interoperability.
* **Chapter 09:** [`09. Snowpark, Python UDFs & Streamlit in Snowflake.md`](Snowflake/09.%20Snowpark%2C%20Python%20UDFs%20%26%20Streamlit%20in%20Snowflake.md) — Snowpark DataFrame lazy AST pushdown, Vectorized PyArrow UDFs, Anaconda sandbox, Streamlit in Snowflake (SiS).
* **Chapter 10:** [`10. Cortex AI, Machine Learning & Production Lakehouse Blueprint.md`](Snowflake/10.%20Cortex%20AI%2C%20Machine%20Learning%20%26%20Production%20Lakehouse%20Blueprint.md) — Cortex LLM SQL functions (`COMPLETE()`, `SUMMARIZE()`), Vector embeddings, Cortex Search hybrid retrieval, Snowflake ML, production RAG.

