# Sourced by the analysis runners.  make_root <dir>: a separate data root that reads the main root's inputs and
# m01-m03 products (symlinked or copied), so an analysis that retrains the chain never touches the final model.
make_root() {
  local dir=$1 main=$GLOBAL_D50_DATA
  mkdir -p "$dir"/output/model "$dir"/output/qc "$dir"/model "$dir"/work
  ln -sfn "$main"/input "$dir"/input
  for f in model_predict.parquet river_points.parquet; do ln -sfn "$main"/work/$f "$dir"/work/$f; done
  cp "$main"/output/model/{observations.csv,train.parquet,test.parquet,design_columns.json,transform_params.csv} \
     "$dir"/output/model/
  cp "$main"/output/qc/{m01,m02,m03}.json "$dir"/output/qc/
}
